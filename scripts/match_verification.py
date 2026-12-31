#!/usr/bin/env python3
"""Match two routing controls on a fixed, disjoint set of teacher keys.

Fit on exactly the first four spans of the primary teacher-forced run.
Use no target words, model losses, or outputs of the comparison run. An
aggregate histogram and order statistics suffice to reproduce both choices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute import mass_guard
from scripts.replay_verification import masks_and_penalties, mass_threshold, UNIFORM_DELTA

ARTIFACT = ROOT / "artifacts" / "verification_matched.npz"
SPAN = 512
N_FIT = 4
WIDTH = 8
K = 6
SCALE = 1000
GRID = np.arange(0, 3 * SCALE + 1) / SCALE


def _union(first, mask, width):
    ids = mass_guard.membership(first, len(mask)).reshape(-1, width, len(mask))
    return int((ids.any(axis=1) & ~mask).sum())


def _crossing_steps(keys, hot, curve, width):
    """First grid index at which a distinct cold ID stops being charged.

    The r-th cold ID beats the (k-r+1)-th hot ID iff it belongs to the
    penalized top k (1-based ranks, stable within each group). Use exactly
    float32 subtraction and the tie rule at the boundary. A binary search
    also handles nonintegral gaps close to a grid point.
    """
    n, experts = keys.shape
    k = curve.exact.shape[1]
    if n % width or hot.sum() < k or keys.dtype != np.float32:
        raise ValueError("need full blocks, float32 keys and at least k residents")
    row, rank = np.nonzero(np.arange(k)[None, :] < curve.count)
    cold = curve.cold[row, rank]
    alt = curve.hot[row, k - 1 - rank]
    a, b = keys[row, cold], keys[row, alt]
    lo = np.zeros(len(row), dtype=np.int32)
    hi = np.full_like(lo, len(GRID))
    grid = GRID.astype(np.float32)
    for _ in range(len(GRID).bit_length()):
        mid = (lo + hi) // 2
        value = a - grid[mid]
        keep = (value > b) | ((value == b) & (cold < alt))
        lo, hi = np.where(keep, mid, lo), np.where(keep, hi, mid)
    table = np.zeros((n // width, experts), dtype=np.int32)
    np.maximum.at(table, (row // width, cold), hi)
    return table[table > 0]


def match(limits, counts, delta, tau):
    if (counts.dtype.kind not in "iu" or counts.shape != GRID.shape or np.any(counts[1:] > counts[:-1])
            or counts[-1] < 0 or counts[0] != len(limits) or not 0 <= tau < 1
            or not np.any(GRID == delta)):
        raise ValueError("invalid or incompatible matching curves")
    target = int(counts[np.flatnonzero(GRID == delta)[0]])
    high = int(np.count_nonzero(limits > tau))
    low_tau = mass_guard.match_union(limits, target)
    step = int(np.argmin(np.abs(counts.astype(np.int64) - high)))
    return {
        "exact": len(limits),
        "uniform": {"delta": delta, "union": target},
        "mass_guard": {"tau": tau, "union": high},
        "uniform_match": {"delta": float(GRID[step]), "union": int(counts[step])},
        "mass_match": {"tau": low_tau, "union": int(np.count_nonzero(limits > low_tau))},
    }


def fit(capture, report, dest):
    meta = json.loads(report.read_text())
    plan = meta["span_schedule"]
    if (plan["offset"], plan["stride"], plan["length"]) != (8192, 8192, SPAN) or len(meta["spans"]) < N_FIT:
        raise ValueError("need the first four full primary spans")
    keys, scores = (np.load(capture / (name + ".npy"), mmap_mode="r") for name in ("keys", "scores"))
    masks = masks_and_penalties()[0]
    tau = mass_threshold()
    if (keys.shape != (len(masks), plan["n_spans"] * SPAN, masks.shape[1])
            or keys.shape != scores.shape or meta["tv_limit"] != tau
            or meta["uniform_penalty"] != UNIFORM_DELTA
            or hashlib.sha256(masks.tobytes()).hexdigest() != meta["mask_sha256_u8"]):
        raise ValueError("incompatible keys or primary configuration")
    limits, steps, sha = [], [], hashlib.sha256()
    local_tokens, local_blocks = [], []
    for layer, hot in enumerate(masks):
        z, g = (a[layer, :SPAN*N_FIT] for a in (keys, scores))
        sha.update(z.tobytes())
        sha.update(g.tobytes())
        curve = mass_guard.frontier(z, g, hot, K)
        dense = mass_guard.membership(curve.exact, len(hot))
        local_tokens.append(dense.sum(axis=0))
        local_blocks.append(dense.reshape(-1, WIDTH, len(hot)).any(axis=1).sum(axis=0))
        limits.append(mass_guard.critical_thresholds(curve, len(hot), WIDTH))
        steps.append(_crossing_steps(z, hot, curve, WIDTH))
    tv = np.sort(np.concatenate(limits)).astype(np.float32)
    hist = np.bincount(np.concatenate(steps), minlength=len(GRID)+1)
    counts = (hist.sum() - hist.cumsum())[:-1]
    result = match(tv, counts, UNIFORM_DELTA, tau)
    # An independent sort checks both chosen uniform controls. In finite
    # precision, near-ties can reorder cold IDs after common subtraction.
    for name in ("uniform", "uniform_match"):
        delta = np.float32(result[name]["delta"])
        direct = sum(_union(mass_guard._top(np, z[:N_FIT*SPAN] - delta * (~hot).astype(np.float32), K),
                            hot, WIDTH) for z, hot in zip(keys, masks))
        if direct != result[name]["union"]:
            raise AssertionError("penalty crossing count disagrees with direct sort")
    if sum(row["exact"]["cold_union"] for row in meta["spans"][:N_FIT]) != len(tv):
        raise AssertionError("teacher capture does not match primary run")
    with dest.open("xb") as handle:
        np.savez_compressed(handle, limits=tv, counts=counts, delta=UNIFORM_DELTA, tau=tau,
                            local_tokens=np.asarray(local_tokens, dtype="<u2"),
                            local_blocks=np.asarray(local_blocks, dtype="<u2"),
                            keys_scores_sha256=sha.hexdigest(), text_sha256=meta["text_sha256"],
                            mask_sha256_u8=meta["mask_sha256_u8"], fit_spans=N_FIT,
                            length=SPAN, offset=8192, stride=8192, width=WIDTH, top_k=K)


def read(path=ARTIFACT):
    with np.load(path, allow_pickle=False) as data:
        return match(data["limits"], data["counts"], float(data["delta"]), float(data["tau"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, help="Use only to fit a new archive from private keys")
    ap.add_argument("--report", type=Path, default=ROOT/"benchmarks/results/verification_quality.json")
    ap.add_argument("--archive", type=Path, default=ARTIFACT)
    args = ap.parse_args()
    if args.capture:
        fit(args.capture, args.report, args.archive)
    print(json.dumps(read(args.archive), indent=2))

