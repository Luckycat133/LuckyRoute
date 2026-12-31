#!/usr/bin/env python3
"""Controlled teacher-forced routing transfer on three additional checkpoints.

One isolated process and one model per invocation. Fit placement and the
uniform control on separate prologues. No serving times or generated text.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import multimodel_ppl_bench as legacy, verification_quality as quality
from luckyroute import family_routing as fr, mass_guard as mg, paid_guard, subset_guard
from luckyroute._safety import atomic_write_text
from luckyroute.block_placement import block_counts
from luckyroute.placement_transfer import rank_mask

START, STRIDE, LENGTH = 9216, 8192, 256
PILOT, CALIBRATE, TEST, WIDTH = 4, 4, 12, 8
TOTAL = PILOT + CALIBRATE + TEST
FRACTION = .48
RESULTS = ROOT / "benchmarks/results"
ARTIFACTS = ROOT / "artifacts"


@dataclass(frozen=True)
class Model:
    title: str
    layers: int
    experts: int
    k: int
    vocab: int
    gate_names: tuple[str, ...]
    function: str

    @property
    def cap(self):
        return round(self.experts * FRACTION)


MODELS = {
    "qwen4": Model("Qwen4-35B-A3B", 40, 256, 8, 248320,
                   ("Qwen4ExpSparseMoeBlock", "Qwen3_5MoeSparseMoeBlock"), "__call__"),
    "nano95": Model("NemoChonk-Nano-95B", 28, 512, 10, 262144, ("MistralLatentMoE",), "_route"),
    "glm53": Model("GLM-5.3-Flash", 42, 288, 8, 154880, ("Glm5NextMoEGate", "MoEGate"), "__call__"),
}


def paths(key):
    return RESULTS / f"family_{key}.json", ARTIFACTS / f"family_{key}.npz"


def controls(spec, counts, critical_tv, critical_penalty):
    """Both sets of critical values refer to the same calibration blocks."""
    blocks = PILOT * LENGTH // WIDTH
    if (counts.shape != (spec.layers, spec.experts) or counts.dtype.kind not in "iu"
            or (counts < 0).any() or counts.max() > blocks
            or np.any(counts.sum(axis=1) < blocks * spec.k)
            or np.any(counts.sum(axis=1) > PILOT * LENGTH * spec.k)
            or critical_tv.shape != critical_penalty.shape or critical_tv.ndim != 1
            or not 0 < len(critical_tv) <= spec.layers * CALIBRATE * LENGTH * spec.k
            or any(v.dtype.kind != "f" or not np.isfinite(v).all() or (v < 0).any()
                   or (v[1:] < v[:-1]).any() for v in (critical_tv, critical_penalty))
            or np.any(critical_tv > 1)
            or spec.cap < spec.k):
        raise ValueError("invalid placement or calibration arrays")
    masks = rank_mask(counts, (spec.cap,)*spec.layers)
    tau = float(quality.mass_threshold())
    target = int((critical_tv > tau).sum())
    delta, matched = fr.match_penalty(critical_penalty, target)
    return masks, dict(mask_sha256_u8=quality.digest(masks.tobytes()), slots=int(masks.sum()),
                       per_layer=spec.cap, tau=tau, uniform_penalty=delta,
                       calibration_native=len(critical_tv), calibration_target=target,
                       calibration_matched=matched)


def check_calibration(spec, captured, roster, plan):
    """Independently count the two frozen-key budgets and check both reuse rules."""
    if len(captured) != CALIBRATE or any(len(span) != spec.layers for span in captured):
        raise ValueError("incomplete calibration")
    expected = {"exact": "calibration_native", "parallel": "calibration_target",
                "uniform": "calibration_matched"}
    totals = dict.fromkeys(expected, 0)
    for span in captured:
        for (z, g, native), mask in zip(span, roster):
            def cold(mode):
                ids = fr.choose(mode, z, g, native, mask, plan["tau"], plan["uniform_penalty"], WIDTH)
                return mg.membership(ids, spec.experts).reshape(-1, WIDTH, spec.experts).any(axis=1) & ~mask

            for name, alternate in (("exact", None), ("uniform", "uniform_recover"),
                                    ("parallel", "parallel_first")):
                union = cold(name)
                if alternate and not np.array_equal(cold(alternate), union):
                    raise RuntimeError(f"recovery changed the fixed-input union for {name}")
                totals[name] += int(union.sum())
    if any(totals[name] != plan[field] for name, field in expected.items()):
        raise RuntimeError(f"fixed-input counts disagree with the analytic thresholds: {totals}")
    return totals


def load_model(key, path):
    """Reuse locally installed loaders. Only the largest family needs physical offload."""
    import mlx.core as mx
    import omlx.patches as patches
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    mx.set_cache_limit(256 * 1024**2)
    mx.set_wired_limit(min(148 * 1024**3, int(mx.device_info()["max_recommended_working_set_size"])))
    if hasattr(patches, "install_all"):
        patches.install_all()
    maybe_apply_pre_load_patches(str(path), for_vlm=True)
    if key == "nano95":
        from omlx.patches.mistral_large5.loading import load
        model, processor = load(str(path), lazy=True, load_vision=False, trust_remote_code=False)
    else:
        from mlx_vlm import load
        # The local Qwen tokenizer ships as Python and tiktoken data.
        model, processor = load(str(path), lazy=True, trust_remote_code=key == "qwen4")
    if key == "glm53":
        from omlx.patches import moe_expert_offload as engine
        wrapped = engine.apply_moe_expert_offload(model, str(path), FRACTION, mtp_resident=False)
        if wrapped < MODELS[key].layers:
            raise RuntimeError(f"physical offload covers only {wrapped} layers")
        engine.materialize_offload_state(model)
    mx.eval(model.parameters())
    return model, getattr(processor, "tokenizer", processor)


def normalized(mx, scores, ids, scale):
    selected = mx.take_along_axis(scores, ids, -1)
    denom = mx.maximum(mx.sum(selected, axis=-1, keepdims=True), 1.e-20)
    return (selected / denom) * scale


class GateStudy:
    """One forward at a time. Inspect only this model's routed layer calls."""

    def __init__(self, mx, model, key):
        self.key, self.spec, self.mx, self.model = key, MODELS[key], mx, model
        names = self.spec.gate_names
        found = {type(m) for _, m in model.named_modules() if type(m).__name__ in names}
        if len(found) != 1:
            raise RuntimeError(f"expected one routed class, found {found}")
        self.cls = found.pop()
        self.native = getattr(self.cls, self.spec.function)
        self.layer_order = []
        self.masks, self.delta = None, None
        self.tau = float(quality.mass_threshold())
        self.shim_checks = 0

    @contextmanager
    def installed(self):
        cls, method = self.cls, self.spec.function
        own = method in vars(cls)
        if getattr(cls, method) is not self.native:
            raise RuntimeError("unexpected gate replacement")

        def hook(gate, x):
            return self.dispatch(gate, x)

        setattr(cls, method, hook)
        try:
            yield
        finally:
            if own:
                setattr(cls, method, self.native)
            else:
                delattr(cls, method)

    def dispatch(self, gate, x):
        """Compute the native scores. Preserve each model's expert and residual path."""
        mx, k = self.mx, self.spec.k
        if not gate.norm_topk_prob or gate.top_k != k:
            raise RuntimeError("expected normalized native top-k")
        if self.key == "qwen4":
            scores = mx.softmax(gate.gate(x), axis=-1, precise=True)
            original = mx.stop_gradient(mx.argpartition(scores, kth=-k, axis=-1)[..., -k:])
            raw = mx.take_along_axis(scores, original, -1)
            weights = raw / raw.sum(axis=-1, keepdims=True)
            ids, selected = self.record(gate, scores, scores, original, weights, 1.)
            routed = (gate.switch_mlp(x, ids) * selected[..., None]).sum(axis=-2)
            shared = gate.shared_expert(x)
            scale = (gate._shared_expert_scale(x) if hasattr(gate, "_shared_expert_scale")
                     else mx.sigmoid(gate.shared_expert_gate(x)))
            return routed + scale * shared
        original, weights = self.native(gate, x)
        if self.key == "nano95":
            if gate.scoring_func != "sigmoid" or gate.router_bias_space == "logit":
                raise RuntimeError("unexpected gate score domain")
            scores = mx.sigmoid(gate.gate(x).astype(mx.float32))
            bias = gate.router_biases
        else:
            if gate.n_group != 1 or gate.topk_group != 1:
                raise RuntimeError("group-limited selection is outside this study")
            scores = mx.sigmoid(x.astype(mx.float32) @ gate.weight.astype(mx.float32).T)
            bias = gate.e_score_correction_bias
        z = scores if bias is None else scores + bias.astype(mx.float32)
        return self.record(gate, z, scores, original, weights, float(gate.routed_scaling_factor))

    def record(self, gate, keys, scores, indices, weights, scale):
        mx, spec = self.mx, self.spec
        pos = len(self.observed)
        if (pos >= spec.layers or id(gate) in self.observed or indices.shape[-1] != spec.k
                or indices.size != LENGTH*spec.k or scores.size != LENGTH*spec.experts):
            raise RuntimeError(f"unexpected gate geometry at {pos}, {indices.shape}, {scores.shape}")
        self.observed.append(id(gate))
        z = keys.reshape(LENGTH, spec.experts).astype(mx.float32)
        g = scores.reshape(LENGTH, spec.experts).astype(mx.float32)
        native = indices.reshape(LENGTH, spec.k)
        native_mask = mg.membership(native, spec.experts, xp=mx)
        lowest = mx.min(mx.take_along_axis(z, native, -1), axis=1)
        outside = mx.max(mx.where(native_mask, -float("inf"), z), axis=1)
        if self.mode == "exact":
            # Compare at the native inputs, including any backend boundary ties.
            replay = normalized(mx, scores, indices, scale)
            checks = mx.stack([
                mx.min(lowest - outside), mx.max(mx.abs(replay.astype(mx.float32) - weights)),
                mx.min(mx.sum(native_mask, axis=1)).astype(mx.float32),
                mx.sum(lowest == outside).astype(mx.float32),
            ])
            self.checks.append(checks)
        if self.masks is None:
            self.captured.append((z, g, native))
            return indices, weights
        hot = self.masks[pos]
        ids = fr.choose(self.mode, z, g, native, hot, self.tau, self.delta, WIDTH, xp=mx)
        selected = mg.membership(ids, spec.experts, xp=mx)
        old = mx.take_along_axis(g, native, -1)
        common = mx.sum(old * mx.take_along_axis(selected, native, -1), axis=1)
        denom = mx.maximum(old.sum(axis=1), mx.take_along_axis(g, ids, -1).sum(axis=1))
        tv = mx.clip(1. - common / mx.maximum(denom, 1.e-20), 0., 1.)
        cold = mx.any(selected.reshape(-1, WIDTH, spec.experts), axis=1) & ~hot
        self.rows.append(mx.stack([v.astype(mx.float32) for v in (
            mx.sum(cold), mx.sum(~hot[ids]), mx.sum(tv), mx.max(tv),
            mx.min(lowest - outside), mx.min(mx.sum(selected, axis=1)))]))
        if self.mode == "exact":
            return indices, weights
        ids = ids.reshape(indices.shape).astype(indices.dtype)
        changed = mx.any(ids != indices, axis=-1, keepdims=True)
        adjusted = normalized(mx, scores, ids, scale).astype(weights.dtype)
        return ids, mx.where(changed, adjusted, weights)

    def logits(self, inputs):
        out = legacy._forward_logits(self.model, inputs)
        if tuple(out.shape) != (1, LENGTH, self.spec.vocab):
            raise RuntimeError(f"expected a complete vocabulary distribution, got {out.shape}")
        return out[0].astype(self.mx.float32)

    def forward(self, span, mode="exact", teacher=None):
        mx = self.mx
        self.observed, self.captured, self.rows, self.checks = [], [], [], []
        self.mode = mode
        inputs = mx.array(span[None, :-1], dtype=mx.int32)
        if mode == "exact":
            original = self.logits(inputs)
            mx.eval(original)
        with self.installed():
            logits = self.logits(inputs)
            if mode == "exact":
                same = mx.all(logits == original)
                checks = mx.stack(self.checks)
                mx.eval(same, checks)
                values = np.array(checks)
                if (not same.item() or not np.isfinite(values).all() or values[:, 0].min() < 0.
                        or values[:, 1].max() > 2.e-6 or values[:, 2].min() != self.spec.k):
                    raise RuntimeError(f"native control failed: equality={same.item()}, "
                                       f"min gap={values[:, 0].min()}, weight error={values[:, 1].max()}")
                self.shim_checks += 1
                self.check_log.append(dict(tied_rows=int(values[:, 3].sum()),
                                           max_weight_error=float(values[:, 1].max())))
                del original
            if len(self.observed) != self.spec.layers or (self.layer_order and self.layer_order != self.observed):
                raise RuntimeError(f"missing or reordered gates ({len(self.observed)} calls)")
            self.layer_order = self.observed
            if self.masks is None:
                mx.eval(logits, *(v for triplet in self.captured for v in triplet))
                return [(np.array(z), np.array(g), np.array(ids)) for z, g, ids in self.captured]
            logp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
            ref = logp if teacher is None else teacher
            labels = mx.array(span[1:], dtype=mx.int32)
            nll = -logp[mx.arange(LENGTH), labels]
            kl = mx.sum(mx.exp(ref) * (ref-logp), axis=1)
            same_top = mx.sum(mx.argmax(logp, axis=1) == mx.argmax(ref, axis=1))
            metrics = mx.stack(self.rows)
            mx.eval(logp, metrics, nll, kl, same_top)
        s = np.array(metrics)
        ce, d = (np.array(v, dtype=np.float64) for v in (nll, kl))
        if (not all(np.isfinite(v).all() for v in (s, ce, d)) or d.min() < -1e-4 or s[:, 4].min() < 0.
                or s[:, 5].min() != self.spec.k):
            raise ValueError("invalid routing geometry, logits or divergence")
        if not mode.startswith("uniform") and s[:, 3].max() > self.tau + 2e-6:
            raise ValueError("local TV constraint exceeded")
        return dict(nll=float(ce.mean()), kl=float(d.mean()), top1=int(same_top.item()),
                    cold_union=int(s[:, 0].sum()), cold_assignments=int(s[:, 1].sum()),
                    gate_tv=float(s[:, 2].mean(dtype=np.float64)/LENGTH),
                    max_gate_tv=float(s[:, 3].max()), vocab=self.spec.vocab), logp if teacher is None else None

    def calibrate(self, spans, archive):
        spec = self.spec
        counts = np.zeros((spec.layers, spec.experts), dtype=np.int64)
        self.check_log = []
        for i, span in enumerate(spans[:PILOT]):
            for layer, (_, _, ids) in enumerate(self.forward(span)):
                counts[layer] += block_counts(ids, spec.experts, WIDTH)
            self.mx.clear_cache()
            print(f"placement {i+1}/{PILOT}", flush=True)
        hot = rank_mask(counts, (spec.cap,)*spec.layers)
        tvals, pvals, calibration = [], [], []
        for i, span in enumerate(spans[PILOT:PILOT+CALIBRATE]):
            calibration.append(self.forward(span))
            for (z, g, ids), mask in zip(calibration[-1], hot):
                curve = mg.frontier(fr.ordered_keys(z, ids), g, mask, spec.k)
                tvals.append(mg.critical_thresholds(curve, spec.experts, WIDTH))
                pvals.append(fr.penalty_thresholds(z, curve, mask, WIDTH))
            self.mx.clear_cache()
            print(f"calibration {i+1}/{CALIBRATE}", flush=True)
        tv, gaps = np.sort(np.concatenate(tvals)), np.sort(np.concatenate(pvals))
        roster, data = controls(spec, counts, tv, gaps)
        self.recount = check_calibration(spec, calibration, roster, data)
        self.masks = [self.mx.array(h) for h in roster]
        self.captured = []
        self.delta = data["uniform_penalty"]
        with archive.open("xb") as f:
            np.savez_compressed(f, pilot_counts=counts, critical_tv=tv, critical_penalty=gaps,
                                span_sha256=[quality.digest(x.tobytes()) for x in spans])
        return data


def sources():
    return [Path(__file__), Path(legacy.__file__), Path(quality.__file__), quality.THRESHOLDS,
            Path(inspect.getsourcefile(block_counts)), Path(inspect.getsourcefile(rank_mask)),
            *(Path(m.__file__) for m in (fr, mg, paid_guard, subset_guard))]


def swap():
    return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()


def run(args):
    key, spec = args.family, MODELS[args.family]
    mode_names = fr.MODES
    out, archive = paths(key)
    if args.output_dir:
        out, archive = (args.output_dir / p.name for p in (out, archive))
    numbers = dict(offset=START, stride=STRIDE, length=LENGTH, pilot=PILOT, calibration=CALIBRATE, scored=TEST)
    print(spec.title, numbers, "cap", spec.cap, "modes", mode_names)
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("use scripts/quiet_gpu_runner.sh for live studies")
    if out.exists() or archive.exists():
        raise FileExistsError("use fresh report and archive locations")
    out.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMLX_HOTROUTE_PROFILE="off", OMLX_V41_PREFETCH_MODE="off")
    text = quality._read_text(args.arrow)
    text_hash = quality.digest(text.encode())
    if text_hash != json.loads((RESULTS / "verification_quality.json").read_text())["text_sha256"]:
        raise ValueError("corpus mismatch")
    import mlx.core as mx
    directory = args.model_dir / legacy.MODEL_PRESETS[key]["model_id"]
    files = [directory / s for s in ("config.json", "model.safetensors.index.json", "tokenizer_config.json")]
    files.extend([directory / n for n in ("tokenizer.json", "tiktoken.model", "tokenization_qwen4.py",
                                          "encoding_qwen4.py") if (directory / n).is_file()])
    start_swap = swap()
    print("swap on entry", start_swap)
    model, tokenizer = load_model(key, directory)
    spans = quality.spans(tokenizer.encode(text), TOTAL, LENGTH, START, STRIDE)
    study = GateStudy(mx, model, key)
    print("gate", study.cls.__name__, "fit on separate inputs")
    plan = study.calibrate(spans, archive)
    report = dict(
        model=spec.title, evidence="GPU teacher forcing with fixed simulated residency. No live serving.",
        physical_offload_fraction=FRACTION if key == "glm53" else None,
        width=WIDTH, layers=spec.layers, experts=spec.experts, top_k=spec.k,
        hardware=mx.device_info()["device_name"], versions={n: version(n) for n in ("omlx", "mlx", "mlx-vlm")},
        files={p.name: quality.digest(p.read_bytes()) for p in (*files, *sources(), archive)},
        gate_name=study.cls.__name__, gate_source_sha256=quality.digest(Path(inspect.getfile(study.native)).read_bytes()),
        calibration_recount=study.recount,
        text_sha256=text_hash, span_sha256_le_i64=[quality.digest(x.tobytes()) for x in spans],
        schedule=numbers, plan=plan, spans=[], control_checks=study.check_log, complete=False)
    print("matched controls", plan)
    for i, span in enumerate(spans[-TEST:]):
        teacher, row = None, {}
        for mode in mode_names:
            m, ref = study.forward(span, mode, teacher)
            if mode == "exact":
                teacher = ref
            row[mode] = m
            mx.clear_cache()
            print(f"{i+1}/{TEST} {mode} nll={m['nll']:.5f} kl={m['kl']:.5f} "
                  f"cold={m['cold_union']} tv={m['max_gate_tv']:.6f} {swap()}", flush=True)
        del teacher
        report["spans"].append(row)
        atomic_write_text(out, json.dumps(report, indent=2, allow_nan=False)+"\n")
    report.update(summary=quality.summarize(report["spans"], LENGTH),
                  exact_forward_matches=study.shim_checks, complete=True)
    atomic_write_text(out, json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("swap on exit", swap())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("--model-dir", type=Path, default=Path(legacy.DEFAULT_MODEL_DIR))
    parser.add_argument("--arrow", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args())
