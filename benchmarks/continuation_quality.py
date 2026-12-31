#!/usr/bin/env python3
"""Test calibrated continuation prices on disjoint DeepSeek-V4.1 passages.

Save the native shortlists for the first 64 positions in every 512-position
span for a separate fixed-input CPU comparison. Never read that sample
to tune the model-forward experiment. Use scripts/quiet_gpu_runner.sh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import replay_continuation as replay

T, W, K = replay.LENGTH, replay.W, replay.K
L, E = replay.trial.LAYERS, replay.trial.E
START, STRIDE, SPANS, SAMPLE = 9216, 8192, 16, 64
ARCHIVE = ROOT / "artifacts/continuation_shortlists.npz"
REPORT = ROOT / "benchmarks/results/continuation_quality.json"


def sources(plan):
    return [Path(__file__), *replay.inputs(), plan]


def experiment(plan):
    return {
        **{k: plan[k] for k in ("prices", "scale", "observations", "target", "predicted")},
        "policies": list(replay.MODES), "sample_prefix": SAMPLE,
    }


class Collector:
    """Retain a small predeclared sample of native inputs for exact replay."""

    def __init__(self, plan):
        self.plan = plan
        self.hot = quality.masks_and_penalties()[0]
        self.pending = []
        self.samples = []

    def flush(self, mx):
        if len(self.pending) != L or len(self.samples) >= SPANS:
            raise RuntimeError("incomplete or duplicate span")
        actual, ids, keys, mixing, checks = (mx.stack(col) for col in zip(*self.pending))
        mx.eval(actual, ids, keys, mixing, checks)
        if not np.array(checks).all():
            raise RuntimeError("changed layer order or masks")
        exact = np.array(actual)
        hot = self.hot[:, None, :]
        chosen = replay.mg.membership(exact.reshape(-1, K), E).reshape(L, T//W, W, E)
        loads = (chosen.any(2) & ~hot).sum(axis=-1).astype(np.uint8)
        self.samples.append((np.array(ids).astype(np.uint16), np.array(keys), np.array(mixing), loads))
        self.pending.clear()

    def __call__(self, xp, mode, z, g, hot, pen, scale, threshold):
        if mode != "exact":
            if self.pending:
                self.flush(xp)
            return replay.lookup(xp, mode, z, g, hot, self.plan)
        j = len(self.pending)
        if j >= L or z.shape != (T, E):
            raise RuntimeError("unexpected native geometry")
        native = quality._order(xp, z, K)
        resident = quality._order(xp, xp.where(hot, z[:SAMPLE], -float("inf")), K)
        ids = xp.concatenate([native[:SAMPLE], resident], axis=-1)
        self.pending.append((native, ids, xp.take_along_axis(z[:SAMPLE], ids, -1),
                             xp.take_along_axis(g[:SAMPLE], ids, -1), xp.all(hot == xp.array(self.hot[j]))))
        return native

    def finish(self, archive, report):
        if self.pending or len(self.samples) != SPANS:
            raise RuntimeError("missing native sample")
        ids, keys, scores, loads = (np.stack(col) for col in zip(*self.samples))
        if loads.sum(axis=(1, 2)).tolist() != [r["exact"]["cold_union"] for r in report["spans"]]:
            raise RuntimeError("inconsistent native workload")
        with archive.open("xb") as f:
            np.savez_compressed(f, ids=ids, keys=keys, scores=scores, loads=loads,
                                spans=report["span_sha256_le_i64"])


def run(args):
    if args.live and args.archive.exists():
        raise FileExistsError("choose a fresh archive")
    plan = replay.read_plan(args.plan)
    args.offset, args.stride, args.length, args.n_spans = START, STRIDE, T, SPANS
    args.capture = None
    selector = Collector(plan)
    quality.run(args, modes=replay.MODES, selector=selector, extra_files=sources(args.plan),
                match_plan=experiment(plan), limits={"parallel": quality.mass_threshold()})
    if args.live:
        report = json.loads(args.out.read_text())
        selector.finish(args.archive, report)
        report["files"][args.archive.name] = quality.digest(args.archive.read_bytes())
        report["evidence"] = ("GPU teacher forcing with simulated masks. "
                              "Fixed-input analysis uses only the first 64 positions of each native span.")
        atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--plan", type=Path, default=replay.PLAN)
    ap.add_argument("--live", action="store_true")
    run(ap.parse_args())

