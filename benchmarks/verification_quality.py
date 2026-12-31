#!/usr/bin/env python3
"""Teacher-forced GPU quality experiment with an emulated, fixed resident set.

No speculative proposals, adaptive cache, throughput estimates or text outputs.
Use scripts/quiet_gpu_runner.sh -- <oMLX python> benchmarks/verification_quality.py --live.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute import mass_guard
from luckyroute._safety import atomic_write_text
from scripts.bench_verification import GRID, HEAD, PROFILE, RESIDENT_FRACTION, UNIFORM_DELTA
from scripts.bench_vnext_e2e import DEFAULT_MODEL_DIR, DEFAULT_MODEL_SPECS
from scripts.replay_verification import THRESHOLDS, masks_and_penalties, mass_threshold

MODES = ("exact", "uniform", "single", "prefix", "mass_guard")
WIDTH = 8
K = 6


def spans(ids, n, length, offset, stride):
    if n <= 0 or length <= 0 or length % WIDTH or stride <= length or offset < 0:
        raise ValueError("expected separate spans with a positive multiple of eight predictions")
    if offset + (n - 1) * stride + length >= len(ids):
        raise ValueError("not enough tokens for this schedule")
    return np.asarray([ids[start:start + length + 1]
                       for start in range(offset, offset + n * stride, stride)], dtype="<i8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _read_text(arrow):
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import Dataset, load_dataset
    ds = (Dataset.from_file(str(arrow)) if arrow else
          load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test"))
    return "\n".join(r["text"] for r in ds if r["text"].strip())


def _order(xp, keys, k):
    if xp is np:
        return np.argsort(-keys, axis=-1, kind="stable")[:, :k]
    return xp.argsort(-keys, axis=-1)[:, :k]


def route(xp, mode, z, g, hot, pen, scale, threshold):
    """Vectorized routing over full spans, resetting visibility every width positions."""
    if mode == "exact":
        return _order(xp, z, K)
    if mode == "uniform":
        return _order(xp, z - UNIFORM_DELTA * (~hot).astype(xp.float32), K)
    if mode == "mass_guard":
        curve = mass_guard.frontier(z, g, hot, K, xp=xp)
        return mass_guard.select(z, curve, threshold, WIDTH, xp=xp)
    if mode not in ("single", "prefix"):
        raise ValueError("unknown quality policy")
    leader = xp.argmax(z - scale * pen, axis=-1, keepdims=True)
    rest = xp.where(xp.arange(z.shape[1]) == leader, -float("inf"), z - pen)
    first = xp.concatenate([leader, _order(xp, rest, K - 1)], axis=1)
    if mode == "single":
        return first
    visible = mass_guard.visible_prefix(first, z.shape[-1], WIDTH, xp=xp)
    return _order(xp, xp.where(visible | hot, z, -float("inf")), K)


def _gate_scores(mx, gate, x, image_mask, sequence_start):
    cfg = gate._config
    raw = (x.astype(mx.float32) @ gate.weight.astype(mx.float32).T) / cfg.gate_temp
    if cfg.score_func == "softmax":
        scores = mx.softmax(raw, -1)
    elif cfg.score_func == "sigmoid":
        scores = mx.sigmoid(raw)
    else:
        scores = mx.sqrt(mx.logaddexp(raw, 0))
    bias = gate.bias
    if image_mask is not None and "bias_vl" in gate:
        bias = mx.where(image_mask[..., None], gate.bias_vl, bias)
    if "_sink_penalty" in gate:
        sink = gate._sink_penalty
        if sequence_start:
            sink = mx.where(mx.arange(x.shape[-2])[:, None] > 0, sink, 0.)
        bias = bias + sink
    return scores, scores + bias


class Experiment:
    """Bind the gate hook only inside an isolated evaluation process."""

    def __init__(self, mx, model, selector=route):
        self.selector = selector
        self.layouts = {}
        self.mx = mx
        self.model = model
        self.lm = model.language_model
        self.gates = {id(blk.ffn.gate): i for i, blk in enumerate(self.lm.layers)}
        self.cls = type(self.lm.layers[0].ffn.gate)
        self.native = self.cls.__call__
        hot, pen, self.scales = masks_and_penalties()
        self.tau = mass_threshold()
        if len(self.gates) != len(hot):
            raise ValueError("unexpected number of gates")
        self.hot = [mx.array(h) for h in hot]
        self.pen = [mx.array(p) for p in pen]
        mx.eval(*self.hot, *self.pen)

    def add_layout(self, name, masks, penalties):
        mx = self.mx
        if masks.shape != (len(self.gates), 384) or masks.shape != penalties.shape:
            raise ValueError("invalid experimental layout")
        hot = [mx.array(h) for h in masks]
        pen = [mx.array(p) for p in penalties]
        mx.eval(*hot, *pen)
        self.layouts[name] = (hot, pen)

    def gate(self, gate, x, image_mask=None, sequence_start=False):
        mx, c, lid = self.mx, gate._config, self.gates[id(gate)]
        if (x.ndim != 3 or x.shape[:2] != (1, self.length) or c.n_activated_experts != K
                or not c.norm_topk_prob or c.n_routed_experts != 384 or lid in self.rows):
            raise RuntimeError(f"unexpected gate invocation at {lid}, {x.shape}")
        scores, keys = _gate_scores(mx, gate, x, image_mask, sequence_start)
        g, z = (arr.reshape(self.length, 384) for arr in (scores, keys))
        masks, penalties = self.layouts.get(self.layout, (self.hot, self.pen))
        hot = masks[lid]
        ids = self.selector(mx, self.mode, z, g, hot, penalties[lid], self.scales[lid], self.tau)
        mask = mass_guard.membership(ids, 384, xp=mx)
        union = mx.any(mask.reshape(-1, WIDTH, 384), axis=1) & ~hot
        exact = ids if self.mode == "exact" else _order(mx, z, K)
        native_weights = mx.take_along_axis(g, exact, -1)
        shared = mx.sum(native_weights * mx.take_along_axis(mask, exact, -1), axis=-1)
        idx = ids.reshape(1, self.length, K)
        weights = mx.take_along_axis(scores, idx, -1)
        denom = mx.maximum(mx.sum(native_weights, axis=-1), mx.sum(weights[0], axis=-1))
        tv = mx.clip(1. - shared / mx.maximum(denom, 1e-20), 0., 1.)
        self.rows[lid] = (mx.sum(union), mx.sum(~hot[ids]), mx.sum(tv), mx.max(tv))
        weights = (weights / (mx.sum(weights, -1, keepdims=True) + 1e-20)) * c.route_scale
        if self.mode == "exact":
            native_ids, native_weight = self.native(gate, x, image_mask, sequence_start)
            self.checks.append(mx.all(native_ids == idx) & mx.all(native_weight == weights))
            if self.capture:
                self.saved[lid] = (z, g)
            return native_ids, native_weight
        return idx, weights

    def forward(self, chunk, mode, teacher, capture, layout=None):
        self.layout = layout
        mx = self.mx
        self.mode, self.rows, self.checks, self.saved = mode, {}, [], {}
        self.length, self.capture = len(chunk) - 1, capture
        cache = self.lm.make_cache()
        out = self.model(mx.array(chunk[None, :-1], dtype=mx.int32), cache=cache)
        if out.ndim != 3 or out.shape[:2] != (1, self.length) or len(self.rows) != len(self.gates):
            raise RuntimeError(f"expected logits for every position and layer, got {out.shape}, {len(self.rows)}")
        logits = out[0].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(chunk[1:], dtype=mx.int32)
        nll = -logp[mx.arange(self.length), targets]
        ref = logp if teacher is None else teacher
        kl = mx.sum(mx.exp(ref) * (ref - logp), axis=1)
        same = mx.argmax(logp, axis=1) == mx.argmax(ref, axis=1)
        stats = mx.stack([mx.stack([v.astype(mx.float32) for v in row]) for row in self.rows.values()])
        # Materialize only after all layers. Keep a single span's teacher on device.
        mx.eval(logp, nll, kl, same, stats, *self.checks,
                *(v for pair in self.saved.values() for v in pair))
        if self.checks and not all(bool(t.item()) for t in self.checks):
            raise RuntimeError("reconstructed exact routing disagrees with native gate")
        s = np.array(stats)
        nll, kl = (np.array(v, dtype=np.float64) for v in (nll, kl))
        if not all(np.isfinite(v).all() for v in (s, nll, kl)) or kl.min() < -1e-4:
            raise FloatingPointError("nonfinite or negative KL")
        metrics = {
            "nll": float(nll.mean()), "kl": float(kl.mean()), "top1": int(np.array(same).sum()),
            "cold_union": int(s[:, 0].sum()), "cold_assignments": int(s[:, 1].sum()),
            "gate_tv": float(s[:, 2].sum(dtype=np.float64) / (len(s) * self.length)),
            "max_gate_tv": float(s[:, 3].max()), "vocab": int(logp.shape[-1]),
        }
        if mode == "mass_guard" and metrics["max_gate_tv"] > self.tau + 2e-6:
            raise AssertionError("mass bound exceeded")
        if mode == "exact" and (metrics["top1"] != self.length or abs(metrics["kl"]) > 1e-7):
            raise AssertionError("invalid self-comparison")
        return metrics, logp if mode == "exact" else None


def summarize(chunks, length):
    """Equal-size spans, paired resampling over spans, no independent-token assumption."""
    n = len(chunks)
    ref = np.asarray([c["exact"]["nll"] for c in chunks])
    n_tokens = n * length
    samples = np.random.default_rng(702).integers(0, n, size=(10000, n))
    ans = {}
    for mode in chunks[0]:
        vals = [row[mode] for row in chunks]
        nll = np.array([v["nll"] for v in vals])
        kl = np.array([v["kl"] for v in vals])
        diff = nll - ref
        ans[mode] = {
            "tokens": n_tokens, "ppl": math.exp(float(nll.mean())), "kl": float(kl.mean()),
            "relative_ppl_pct": 100 * math.expm1(float(diff.mean())),
            "ppl_change_span_bootstrap_pct": (100 * np.expm1(
                np.percentile(diff[samples].mean(axis=1), [2.5, 97.5]))).tolist(),
            "kl_span_bootstrap": np.percentile(kl[samples].mean(axis=1), [2.5, 97.5]).tolist(),
            "top1_agreement": sum(v["top1"] for v in vals) / n_tokens,
            "cold_union": sum(v["cold_union"] for v in vals),
            "cold_assignments": sum(v["cold_assignments"] for v in vals),
            "gate_tv": sum(v["gate_tv"] for v in vals) / n,
            "max_gate_tv": max(v["max_gate_tv"] for v in vals),
        }
    return ans


def run(args, *, modes=MODES, selector=route, extra_files=(), match_plan=None,
        layouts=None, layout_for=None, limits=None):
    if not modes or modes[0] != "exact" or len(set(modes)) != len(modes):
        raise ValueError("expected unique policies with the teacher first")
    if not args.live:
        print(f"CPU configuration check. {args.n_spans} spans, {args.length} tokens each, "
              f"width {WIDTH}, modes {modes}. TV threshold {mass_threshold():.8f}.")
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Run --live via scripts/quiet_gpu_runner.sh")
    if args.out.exists() or (args.capture and args.capture.exists()):
        raise FileExistsError("choose fresh report and capture paths")
    text = _read_text(args.arrow)
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load

    mx.set_cache_limit(128 * 1024**2)
    if hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(min(160 * 1024**3, int(mx.device_info()["max_recommended_working_set_size"])))
    model, processor = load(str(args.model), engram_ssd_offload=True, preserve_mtp=False,
                            moe_expert_offload_resident_fraction=RESIDENT_FRACTION, ced_prefill=False, a8_prefill=False)
    ids = processor.tokenizer.encode(text)
    chunks = spans(ids, args.n_spans, args.length, args.offset, args.stride)
    exp = Experiment(mx, model, selector)
    src = [Path(__file__), Path(mass_guard.__file__), ROOT / "scripts" / "replay_verification.py",
           args.model / "config.json", args.model / "model.safetensors.index.json",
           args.model / "tokenizer.json", GRID, PROFILE, HEAD, THRESHOLDS, *extra_files]
    resident, _, _ = masks_and_penalties()
    report = {
        "evidence": "GPU teacher forcing, fixed simulated residency, no live decode or acceptance",
        "model": "DeepSeek-V4.1", "hardware": mx.device_info().get("device_name", platform.machine()),
        "versions": {k: version(k) for k in ("mlx", "omlx", "datasets")},
        "files": {p.name: digest(p.read_bytes()) for p in src},
        "dataset": "WikiText-2 raw test, nonblank rows joined by newline",
        "text_sha256": digest(text.encode()), "target_sha256_le_i64": digest(chunks[:, 1:].tobytes()),
        # Include the initial context token as well as all targets. This lets
        # a second run bind an evaluation suffix to the same native spans.
        "span_sha256_le_i64": [digest(chunk.tobytes()) for chunk in chunks],
        "mask_sha256_u8": digest(resident.tobytes()), "physical_offload_fraction": RESIDENT_FRACTION,
        "logical_resident_slots": int(resident.sum()), "width": WIDTH, "top_k": K,
        "span_schedule": {k: getattr(args, k) for k in ("n_spans", "length", "offset", "stride")},
        "tv_limit": exp.tau, "uniform_penalty": UNIFORM_DELTA,
        "bootstrap": {"unit": "span", "replicates": 10000, "seed": 702},
        "spans": [], "complete": False,
    }
    if layouts:
        if (not layout_for or set(layout_for) - set(modes)
                or set(layout_for.values()) != set(layouts) or "exact" in layout_for):
            raise ValueError("invalid mapping of policies to experimental layouts")
        report["layout_for"] = layout_for
        report["extra_masks_sha256_u8"] = {}
        for name, (masks, penalties) in layouts.items():
            if not np.array_equal(masks.sum(axis=1), resident.sum(axis=1)):
                raise ValueError("experimental layout changes slot capacity")
            exp.add_layout(name, masks, penalties)
            report["extra_masks_sha256_u8"][name] = digest(masks.tobytes())
    if match_plan is not None:
        report["fixed_key_matching"] = match_plan
    traces = []
    if args.capture:
        args.capture.mkdir(parents=True)
        for key in ("keys", "scores"):
            traces.append(np.lib.format.open_memmap(args.capture / f"{key}.npy", mode="w+",
                         dtype="<f4", shape=(40, chunks.shape[0] * args.length, 384)))

    def hook(gate, x, image_mask=None, sequence_start=False):
        return exp.gate(gate, x, image_mask, sequence_start)

    # A class method is patched in this process only. Keep the binding out
    # of the model's parameter tree and always restore it, even on error.
    exp.cls.__call__ = hook
    try:
        for i, chunk in enumerate(chunks):
            row, teacher = {}, None
            for mode in modes:
                t0 = time.monotonic()
                layout = (layout_for or {}).get(mode)
                metrics, ref = exp.forward(chunk, mode, teacher, bool(traces), layout)
                if limits and mode in limits and metrics["max_gate_tv"] > limits[mode] + 2e-6:
                    raise AssertionError("matched mass bound exceeded")
                if mode == "exact":
                    teacher = ref
                    for layer, pair in exp.saved.items():
                        for arr, x in zip(traces, pair):
                            arr[layer, i*args.length:(i+1)*args.length] = np.array(x)
                row[mode] = metrics
                print(f"span {i+1}/{len(chunks)} {mode:11s} NLL {metrics['nll']:.5f} "
                      f"KL {metrics['kl']:.5f} union {metrics['cold_union']} "
                      f"max TV {metrics['max_gate_tv']:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
                mx.clear_cache()
            del teacher
            report["spans"].append(row)
            report["summary"] = summarize(report["spans"], args.length)
            atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        exp.cls.__call__ = exp.native
        for trace in traces:
            trace.flush()
    report["complete"] = True
    report["native_consistency_checks"] = len(chunks) * len(exp.gates)
    atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL_DIR) / DEFAULT_MODEL_SPECS[0].name)
    parser.add_argument("--n-spans", type=int, default=16)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--offset", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=8192)
    parser.add_argument("--arrow", type=Path, help="Cached WikiText-2 raw test split .arrow file")
    parser.add_argument("--capture", type=Path, help="New private directory for optional fixed-key replay")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/verification_quality.json")
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
