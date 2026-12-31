#!/usr/bin/env python3
"""Replace the end of one verifier input, holding length and earlier tokens fixed.

Teacher forcing only. Full visibility is an intentionally noncausal control.
The experiment does not run a draft model or estimate acceptance.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as q
from luckyroute import mass_guard as mg
from luckyroute._safety import atomic_write_text

PLAN = ROOT/"artifacts/suffix_plan.json"
REPORT = ROOT/"benchmarks/results/suffix_quality.json"
PRIMARY = ROOT/"benchmarks/results/verification_quality.json"
START, STRIDE, SPANS, LENGTH = 147456, 2048, 64, 64
W, K, E, L = q.WIDTH, q.K, 384, 40
PREFIX = LENGTH-W
KEPT = (1, 4)
MODES = ("native", "prefix", "whole", "uniform", "whole_uniform", "parallel", "whole_parallel")
VISIBILITY = (("prefix", "whole"), ("uniform", "whole_uniform"), ("parallel", "whole_parallel"))


def plan():
    return dict(start=START, stride=STRIDE, spans=SPANS, length=LENGTH, width=W,
                retained=list(KEPT), modes=list(MODES), donor_shift=LENGTH,
                tau=float(q.mass_threshold()), uniform=float(q.UNIFORM_DELTA))


def pairs(ids):
    if len(ids) < START+(SPANS-1)*STRIDE+2*LENGTH:
        raise ValueError("corpus too short")
    for i in range(SPANS):
        start = START+i*STRIDE
        x = np.asarray(ids[start:start+2*LENGTH], dtype="<i8")
        if x.ndim != 1:
            raise ValueError("expected a token vector")
        original = x[:LENGTH].copy()
        alternatives = {}
        for p in KEPT:
            cut = PREFIX+p
            alt = original.copy()
            alt[cut:] = x[LENGTH+cut:]
            if np.array_equal(alt, original):
                raise ValueError("suffix has no changed input tokens")
            alternatives[p] = alt
        yield original, alternatives


def describe(original, alternatives):
    info = {}
    for p, alt in alternatives.items():
        cut = PREFIX+p
        if len(alt) != LENGTH or not np.array_equal(original[:cut], alt[:cut]):
            raise ValueError("a retained token changed")
        info[str(p)] = dict(digest=q.digest(alt.tobytes()), differing=int(np.sum(alt != original)),
                            first_replaced_differs=bool(original[cut] != alt[cut]))
    return dict(original=q.digest(original.tobytes()), suffixes=info)


def choose(xp, mode, z, g, hot, penalty, scale, tau):
    """Return final IDs and first-pass IDs, both only on the last block."""
    native = mg._top(xp, z, K)
    if mode == "native":
        return native, native
    if mode in ("prefix", "whole"):
        first = q.route(xp, "single", z, g, hot, penalty, scale, tau)
        eligible = xp.broadcast_to(hot, z.shape)
    elif mode in ("uniform", "whole_uniform"):
        first = q.route(xp, "uniform", z, g, hot, penalty, scale, tau)
        eligible = mg.membership(first, E, xp=xp)
    elif mode in ("parallel", "whole_parallel"):
        curve = mg.frontier(z, g, hot, K, xp=xp)
        count = xp.argmax((curve.tv <= tau).astype(xp.int32), axis=1, keepdims=True)
        first = xp.where(xp.arange(K)[None, :] < count, curve.cold, curve.hot[:, ::-1])
        eligible = mg.membership(first, E, xp=xp)
    else:
        raise ValueError("unknown comparator")
    visible = mg.visible_prefix(first, E, W, xp=xp)
    if mode.startswith("whole"):
        visible = xp.broadcast_to(visible[-1:], z.shape)
    if mode not in ("prefix", "whole"):
        visible = visible & mg.membership(native, E, xp=xp)
    result = mg._top(xp, xp.where(eligible | visible, z, -float("inf")), K)
    return result, first


class Output(NamedTuple):
    logits: object
    ids: object
    first: object


class Experiment(q.Experiment):
    """Native first 56 positions, then a single block intervention at each gate."""

    def __init__(self, mx, model):
        super().__init__(mx, model, self.select)

    def evaluate(self, tokens, mode):
        self.mode, self.length = mode, LENGTH
        self.layout, self.capture = None, False
        self.rows, self.checks, self.chosen, self.proposals = {}, [], [], []
        mx = self.mx
        x = mx.array(tokens[None, :], dtype=mx.int32)
        out = self.model(x, cache=self.lm.make_cache())
        if (out.ndim != 3 or out.shape[:2] != (1, LENGTH)
                or len(self.rows) != L or len(self.chosen) != L):
            raise RuntimeError("need logits and route IDs for every layer and position")
        result = Output(out[0].astype(mx.float32), mx.stack(self.chosen), mx.stack(self.proposals))
        good = mx.all(mx.isfinite(result.logits))
        mx.eval(*result, good, *self.checks)
        if not good.item() or not all(t.item() for t in self.checks):
            raise RuntimeError("invalid logits or native gate mismatch")
        if len(self.checks) != (L if mode == "exact" else 0):
            raise RuntimeError("native check count changed")
        return result

    def select(self, xp, mode, z, g, hot, penalty, scale, tau):
        # The parent calls its native hook and validates both ordered IDs
        # and weights for 'exact'. No native observed row uses rerouting.
        mode = "native" if mode == "exact" else mode
        lead = mg._top(xp, z[:PREFIX], K)
        ids, first = choose(xp, mode, z[PREFIX:], g[PREFIX:], hot, penalty, scale, tau)
        full = xp.concatenate((lead, ids), axis=0)
        self.chosen.append(full)
        self.proposals.append(first)
        return full

    def trial(self, original, variants, mode, reverse):
        actual = "exact" if mode == "native" else mode
        reference = self.evaluate(original, actual)
        result = {}
        for p in (KEPT[::-1] if reverse else KEPT):
            alt = self.evaluate(variants[p], actual)
            result[str(p)] = compare(self.mx, reference, alt, p, int(original[PREFIX+p]))
        return result


def compare(xp, original, alternative, kept, target):
    """KL direction is original suffix to donor. The boundary NLL uses one target."""
    cut = PREFIX+kept
    a, b = original.logits[PREFIX:cut], alternative.logits[PREFIX:cut]
    def logp(v):
        top = xp.max(v, axis=1, keepdims=True)
        centered = v-top
        return centered-xp.log(xp.sum(xp.exp(centered), axis=1, keepdims=True))
    x, y = logp(a), logp(b)
    kl = xp.sum(xp.exp(x)*(x-y), axis=1)
    delta = xp.abs(a-b)
    changed = xp.any(original.ids != alternative.ids, axis=2)
    proposal = xp.any(original.first[:, :kept] != alternative.first[:, :kept], axis=2)
    # Index L is a sentinel for no change, otherwise the first affected layer.
    layers = xp.arange(L)
    first_route = xp.min(xp.where(xp.any(changed[:, PREFIX:cut], axis=1), layers, L))
    first_proposal = xp.min(xp.where(xp.any(proposal, axis=1), layers, L))
    metrics = dict(
        first_route=first_route, first_proposal=first_proposal,
        prior_id_changes=xp.sum(changed[:, :PREFIX]),
        prior_logits_max=xp.max(xp.abs(original.logits[:PREFIX]-alternative.logits[:PREFIX])),
        proposal_changes=xp.sum(proposal),
        route_changes=xp.sum(changed[:, PREFIX:cut]),
        logit_changes=xp.sum(xp.any(delta > 0, axis=1)),
        top_changes=xp.sum(xp.argmax(a, axis=1) != xp.argmax(b, axis=1)),
        max_abs=xp.max(delta), kl_sum=xp.sum(kl), kl_max=xp.max(kl),
        original_nll=-x[-1, target], donor_nll=-y[-1, target],
    )
    if xp is not np:
        xp.eval(*metrics.values())
    return {key: x.item() for key, x in metrics.items()}



def sources():
    return (Path(__file__), PLAN)


def protocol(text, ids):
    primary = json.loads(PRIMARY.read_text())
    registered = q.spans(ids, **{("n" if k == "n_spans" else k): v
                               for k, v in primary["span_schedule"].items()})
    if (q.digest(text.encode()) != primary["text_sha256"]
            or q.digest(registered[:, 1:].tobytes()) != primary["target_sha256_le_i64"]):
        raise ValueError("text or tokenization differs from the main study")
    return dict(plan=plan(), text_sha256=primary["text_sha256"],
                inputs=[describe(x, y) for x, y in pairs(ids)],
                main_inputs=primary["target_sha256_le_i64"])


def prepare(args):
    from tokenizers import Tokenizer
    if PLAN.exists():
        raise FileExistsError("plan already present")
    text = q._read_text(args.arrow)
    ids = Tokenizer.from_file(str(args.model/"tokenizer.json")).encode(text).ids
    atomic_write_text(PLAN, json.dumps(protocol(text, ids), indent=2)+"\n")


def header(mx, model_dir):
    src = (Path(q.__file__), Path(mg.__file__), ROOT/"scripts/replay_verification.py",
           model_dir/"config.json", model_dir/"tokenizer.json",
           model_dir/"model.safetensors.index.json", q.GRID, q.PROFILE, q.HEAD, q.THRESHOLDS, *sources())
    return dict(plan=plan(), model="DeepSeek-V4.1", dataset="WikiText-2 raw test, nonblank rows joined by newline",
                protocol="Teacher-forced suffix replacements at fixed shape, no draft generation or timing",
                files={p.name: q.digest(p.read_bytes()) for p in src},
                text_sha256=json.loads(PLAN.read_text())["text_sha256"],
                mask_sha256_u8=q.digest(q.masks_and_penalties()[0].tobytes()),
                hardware=mx.device_info()["device_name"], physical_offload_fraction=q.RESIDENT_FRACTION,
                versions={k: version(k) for k in ("mlx", "omlx", "datasets")})


def resume(args, meta):
    if not args.resume:
        if args.out.exists():
            raise FileExistsError("choose a new file or resume a compatible partial record")
        return {**meta, "spans": [], "complete": False}
    report = json.loads(args.out.read_text())
    if (report.get("complete") is not False or report.get("spans") is None
            or not 0 < len(report["spans"]) < SPANS
            or {k: v for k, v in report.items() if k not in ("spans", "complete")} != meta):
        raise ValueError("resume requires a compatible unfinished report")
    from scripts.summarize_suffix import validate
    validate(report, partial=True)
    return report


def run(args):
    if not args.live:
        if args.prepare:
            prepare(args)
        print(json.dumps(plan()))
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("use scripts/quiet_gpu_runner.sh for full-model work")
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load
    mx.set_cache_limit(128*1024**2)
    if hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(min(160*1024**3, int(mx.device_info()["max_recommended_working_set_size"])))
    report = resume(args, header(mx, args.model))
    data = json.loads(PLAN.read_text())
    text = q._read_text(args.arrow)
    model, processor = load(str(args.model), engram_ssd_offload=True, preserve_mtp=False,
                            moe_expert_offload_resident_fraction=q.RESIDENT_FRACTION, ced_prefill=False,
                            a8_prefill=False)
    ids = processor.tokenizer.encode(text)
    if protocol(text, ids) != data:
        raise ValueError("input pairs do not match the registered plan")
    exp = Experiment(mx, model)

    def hook(gate, x, image_mask=None, sequence_start=False):
        if exp.gates[id(gate)] != len(exp.chosen):
            raise RuntimeError("unexpected layer order")
        return exp.gate(gate, x, image_mask, sequence_start)

    start = len(report["spans"])
    exp.cls.__call__ = hook
    try:
        for i, (base, alternatives) in enumerate(pairs(ids)):
            if i < start:
                continue
            row = {"inputs": data["inputs"][i]}
            for mode in (MODES[::-1] if i%2 else MODES):
                tick = time.monotonic()
                row[mode] = exp.trial(base, alternatives, mode, i%2)
                changes = [row[mode][str(j)]["route_changes"] for j in KEPT]
                print(f"span {i+1}/{SPANS} {mode} changed layer rows {changes} "
                      f"({time.monotonic()-tick:.1f}s)", flush=True)
            row["native_checks"] = L*(len(KEPT)+1)
            report["spans"].append(row)
            report["complete"] = i+1 == SPANS
            atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False)+"\n")
            if i+1-start == args.max_spans:
                break
    finally:
        exp.cls.__call__ = exp.native


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--model", type=Path,
                    default=Path(q.DEFAULT_MODEL_DIR)/q.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--out", type=Path, default=REPORT)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--prepare", action="store_true", help="freeze a new token-only plan")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-spans", type=int, default=SPANS)
    opts = ap.parse_args()
    if not 1 <= opts.max_spans <= SPANS:
        ap.error("max-spans out of range")
    run(opts)

