#!/usr/bin/env python3
"""Fixed-key calibration of two published cache-routing principles, with J=1.

The first-ranked expert is protected. Both methods order by DeepSeek keys,
including router bias. Estimate each layer's key range on the same pilot as
the load controls, excluding large negative sink masks from the range only.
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
from luckyroute import cache_reference as ref, mass_guard, paid_guard
from scripts import match_verification as fit
from scripts.replay_verification import masks_and_penalties, mass_threshold

PATH = ROOT / "artifacts" / "cache_reference.npz"
STEPS = 10000
K, WIDTH = fit.K, fit.WIDTH


def _counts(steps, n, expert, row, width, size):
    table = np.zeros((n // width, size), dtype=np.int32)
    np.maximum.at(table, (row // width, expert), steps)
    hist = np.bincount(table.ravel(), minlength=size+2)
    return hist.sum() - hist.cumsum()[:-1]


def cost_curves(keys, hot, k, width, scale):
    """Search all integer ranks and boosts in increments of 1/10,000."""
    n, experts = keys.shape
    if (hot.sum() < k or n % width or keys.dtype != np.float32
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("invalid calibration geometry or scale")
    order = mass_guard._top(np, keys, experts)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(experts), 1)
    first = order[:, :k]
    cold = ~hot[first]
    row, col = np.nonzero(cold)
    r = np.cumsum(cold, axis=1)[row, col]
    expert = first[row, col]
    alt = mass_guard._top(np, np.where(hot, keys, -np.inf), k)[row, k - r]
    # The r-th cold selection is displaced by the (k-r+1)-th resident.
    # For Max Rank that happens when it enters the promoted set. The
    # first overall selection is protected, regardless of its residency.
    rank_step = np.where(col == 0, experts+1, rank[row, alt] + 1)
    rank_cost = _counts(rank_step, n, expert, row, width, experts)
    x, y = keys[row, expert], keys[row, alt]
    lo = np.zeros(len(row), dtype=np.int32)
    hi = np.full_like(lo, STEPS+1)
    boosts = (np.arange(STEPS+1) / STEPS * scale).astype(np.float32)
    for _ in range((STEPS+1).bit_length()):
        mid = (lo + hi) // 2
        value = y + boosts[mid]
        keep = (col == 0) | (x > value) | ((x == value) & (expert < alt))
        lo, hi = np.where(keep, mid, lo), np.where(keep, hi, mid)
    table = np.zeros((n // width, experts), dtype=np.int32)
    np.maximum.at(table, (row // width, expert), hi)
    hist = np.bincount(table.ravel(), minlength=STEPS + 2)
    return rank_cost, hist.sum() - hist.cumsum()[:-1]


def select(rank, prior, target):
    if (rank.ndim != 1 or len(rank) <= K or prior.shape != (STEPS+1,)
            or rank[K] != prior[0] or not 0 <= target <= prior[0]
            or min(rank[-1], prior[-1]) < 0
            or (np.diff(rank) > 0).any() or (np.diff(prior) > 0).any()):
        raise ValueError("invalid load curves")
    m = int(np.argmin(np.abs(rank[K:] - target))) + K
    step = int(np.argmin(np.abs(prior - target)))
    return {"J": 1, "target": int(target), "max_rank": m, "rank_cost": int(rank[m]),
            "multiplier": step / STEPS, "prior_cost": int(prior[step])}


def fit_controls(path, dest):
    hot = masks_and_penalties()[0]
    keys, scores = [np.load(path / f"{k}.npy", mmap_mode="r")[:, :fit.N_FIT*fit.SPAN]
                    for k in ("keys", "scores")]
    digest = hashlib.sha256()
    ranks, priors, scales, paid = [], [], [], 0
    tau = mass_threshold()
    for z, g, resident in zip(keys, scores, hot):
        digest.update(z.tobytes())
        digest.update(g.tobytes())
        # DeepSeek uses about -10,000 for suppressed IDs in some layers.
        if (not np.isfinite(z).all() or ((z < 0.) & (z > -9000.)).any()
                or np.min((z >= 0).sum(axis=1)) < K):
            raise ValueError("unexpected key range, revisit sink exclusion")
        scale = float((z.max(axis=1) - np.where(z < -9000., np.inf, z).min(axis=1)).mean(dtype=np.float64))
        rc, pc = cost_curves(z, resident, K, WIDTH, scale)
        ranks.append(rc)
        priors.append(pc)
        scales.append(scale)
        paid += fit._union(paid_guard.select_paid(z, g, resident, K, tau, WIDTH), resident, WIDTH)
    with np.load(fit.ARTIFACT) as data:
        if digest.hexdigest() != str(data["keys_scores_sha256"]):
            raise ValueError("different calibration split")
    target = fit.read()["mass_guard"]["union"]
    rc, pc = np.sum(ranks, axis=0), np.sum(priors, axis=0)
    plan = select(rc, pc, target)
    # Verify the fitted settings using independent direct ranking calls.
    rank_seen, prior_seen = 0, 0
    for z, resident, scale in zip(keys, hot, scales):
        rank_seen += fit._union(ref.max_rank(z, resident, K, plan["max_rank"]), resident, WIDTH)
        prior_seen += fit._union(ref.cache_prior(z, resident, K, scale * plan["multiplier"]), resident, WIDTH)
    if (rank_seen, prior_seen) != (plan["rank_cost"], plan["prior_cost"]):
        raise AssertionError("load curve disagrees with direct selection")
    with dest.open("xb") as fp:
        np.savez_compressed(fp, rank=rc, prior=pc, scales=scales, target=target, paid=paid,
                            source=digest.hexdigest(), mask=hashlib.sha256(hot.tobytes()).hexdigest())


def read(path=PATH):
    with np.load(path, allow_pickle=False) as d:
        result = select(d["rank"], d["prior"], int(d["target"]))
        return dict(result, paid_cost=int(d["paid"]), layer_range=d["scales"].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--archive", type=Path, default=PATH)
    args = p.parse_args()
    if args.capture:
        fit_controls(args.capture, args.archive)
    print(json.dumps(read(args.archive), indent=2))
