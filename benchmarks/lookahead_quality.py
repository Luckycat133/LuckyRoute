#!/usr/bin/env python3
"""Observe one-layer forecasts without intervening on the measured forward.

For target layer j+1 the predictor sees the gate INPUT at layer j and
the frozen configuration of j+1. It has no access to target activations.
Prefetch and replacement are simulated separately on CPU. Run --live only
via scripts/quiet_gpu_runner.sh in a fresh process.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import replay_history as hist

START, STRIDE, SPANS, FIT = 15360, 8192, 16, 4
L, E, K, W, T = hist.LAYERS, hist.EXPERTS, hist.K, hist.WIDTH, hist.LENGTH
MODES = ("exact", "mass_guard")
REPORT = ROOT / "benchmarks/results/lookahead_quality.json"
ARCHIVE = ROOT / "artifacts/lookahead.npz"
SCALE = 100
PLAN = dict(source="preceding gate input", fit_spans=FIT, margin_scale=SCALE,
            margin_anchor="unmodified target sixth key at preceding input",
            policies=list(MODES), width=W, slots=[1, 3], waste_per_hundred=[5, 10, 20])


def compress(ids, gaps, experts=E, width=W):
    """Aggregate votes and max signed gaps over a verification block."""
    if (ids.ndim != 3 or ids.shape != gaps.shape or not all(ids.shape)
            or ids.shape[0] % width or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= experts or not np.isfinite(gaps).all()
            or width > 255 or np.any(np.diff(np.sort(ids, axis=2), axis=2) == 0)):
        raise ValueError("invalid lookahead rows")
    length, layers, _ = ids.shape
    shape = (length // width, layers, experts)
    index = (np.arange(length)[:, None, None] // width, np.arange(layers)[None, :, None], ids)
    votes = np.zeros(shape, np.uint8)
    confidence = np.full(shape, -128, np.int8)
    np.add.at(votes, index, 1)
    signed = np.rint(np.clip(gaps, -1.27, 1.27) * SCALE).astype(np.int8)
    np.maximum.at(confidence, index, signed)
    return votes, confidence


def record_into(records):
    class Observer(quality.Experiment):
        def gate(self, gate, x, image_mask=None, sequence_start=False):
            j = self.gates[id(gate)]
            if j != len(self.actual) or self.length != T or image_mask is not None:
                raise RuntimeError("expected text gates in causal layer order")
            mx = self.mx
            if j + 1 < L:
                target = self.lm.layers[j+1].ffn.gate
                score, key = quality._gate_scores(mx, target, x, None, sequence_start)
                z, g = key.reshape(T, E), score.reshape(T, E)
                ids = quality.route(mx, self.mode, z, g, self.hot[j+1], self.pen[j+1],
                                    self.scales[j+1], self.tau)
                original = ids if self.mode == "exact" else quality._order(mx, z, K)
                gap = mx.take_along_axis(z, ids, -1) - mx.take_along_axis(z, original[:, -1:], -1)
                self.hints.append((ids, gap))
            output = super().gate(gate, x, image_mask, sequence_start)
            self.actual.append(output[0].reshape(T, K))
            return output

        def forward(self, chunk, mode, teacher, capture, layout=None):
            self.actual, self.hints = [], []
            metrics, ref = super().forward(chunk, mode, teacher, capture, layout)
            if (layout is not None or len(self.hints) != L-1 or len(self.actual) != L
                    or len(records[mode]) >= SPANS):
                raise RuntimeError("unexpected prediction count or mask")
            mx = self.mx
            ids, gaps = (mx.stack(col, axis=1) for col in zip(*self.hints))
            actual = mx.stack(self.actual, axis=1)
            mx.eval(ids, gaps, actual)
            demand = hist.mg.membership(np.array(actual).reshape(-1, K), E).reshape(-1, W, L, E).any(axis=1)
            votes, margin = compress(np.array(ids), np.array(gaps))
            predicted = votes > 0
            records[mode].append((np.packbits(demand, axis=-1), np.packbits(predicted, axis=-1),
                                  votes[predicted], margin[predicted]))
            self.actual.clear()
            self.hints.clear()
            return metrics, ref

    return Observer


def run(args):
    if args.live and args.archive.exists():
        raise FileExistsError("choose a fresh lookahead archive")
    args.offset, args.stride, args.n_spans, args.length = START, STRIDE, SPANS, T
    args.capture = None
    records = {m: [] for m in MODES}
    with patch.object(quality, "Experiment", record_into(records)):
        quality.run(args, modes=MODES, extra_files=(Path(__file__), Path(hist.__file__)), match_plan=PLAN)
    if not args.live:
        return
    if any(len(rows) != SPANS for rows in records.values()):
        raise RuntimeError("incomplete prediction coverage")
    arrays = [np.stack([np.stack([r[i] for r in rows]) for rows in records.values()]) for i in (0, 1)]
    vectors = [np.concatenate([r[i] for rows in records.values() for r in rows]) for i in (2, 3)]
    report = json.loads(args.out.read_text())
    with args.archive.open("xb") as f:
        np.savez_compressed(f, modes=np.asarray(MODES), spans=report["span_sha256_le_i64"],
                            demand=arrays[0], predicted=arrays[1], count=vectors[0], margin=vectors[1])
    report["files"][args.archive.name] = quality.digest(args.archive.read_bytes())
    report["evidence"] = ("GPU teacher forcing with one-layer forecasts. "
                          "No speculative transfers, live decoding or cache timing.")
    atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--live", action="store_true")
    run(ap.parse_args())

