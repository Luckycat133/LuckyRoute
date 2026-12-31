#!/usr/bin/env python3
"""Separate causal CPU simulation of prefetch coverage and transfer overhead.

One shared staging buffer. Each block visits layers in ascending order.
At the first layer there is no forecast. Staged transfers never perturb
admission, replacement or the routing policy. No bandwidth or latency model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import lookahead_quality as exp, verification_quality as quality
from luckyroute import prefetch_budget as pf
from luckyroute._safety import atomic_write_text
from scripts import replay_history as hist, summarize_quality as stats, summarize_transfer_quality as transfer

BINS = (-10, -3, 0, 1, 3, 6, 10, 20, 40)
N_CELLS = 3 * (len(BINS)+1)
LIMIT = max(exp.PLAN["slots"])


def load(report, archive):
    """Reject incomplete forwards, inconsistent archives or reused spans."""
    primary = json.loads(transfer.PRIMARY.read_text())
    transfer._fingerprints(report, primary, [archive, Path(exp.__file__), Path(hist.__file__)])
    initial = quality.masks_and_penalties()[0]
    rows, _ = stats.validate_report(report, exp.MODES, exp.START, exp.STRIDE, hist.TAU,
                                    quality.digest(initial.tobytes()), int(initial.sum()), n_spans=exp.SPANS)
    hashes = report["span_sha256_le_i64"]
    if (len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or report["fixed_key_matching"] != exp.PLAN or report.get("layout_for")):
        raise ValueError("invalid schedule, masks or prediction settings")
    for offset in (8192, 10240, 11264, 12288, 13312, 14336):
        d = abs(exp.START - offset) % exp.STRIDE
        if min(d, exp.STRIDE-d) <= exp.T:
            raise ValueError("schedule overlaps an earlier experiment")
    with np.load(archive, allow_pickle=False) as data:
        if data["spans"].tolist() != hashes or data["modes"].tolist() != list(exp.MODES):
            raise ValueError("archive spans or policies differ")
        expected = (len(exp.MODES), exp.SPANS, hist.BLOCKS, exp.L, exp.E//8)
        demand, predicted = data["demand"], data["predicted"]
        if (demand.shape != expected or demand.dtype != np.uint8
                or predicted.shape != (*expected[:3], exp.L-1, exp.E//8) or predicted.dtype != np.uint8):
            raise ValueError("bad packed mask geometry")
        demand, predicted = (np.unpackbits(a, axis=-1).view(bool) for a in (demand, predicted))
        count, margin = data["count"], data["margin"]
        if (count.shape != (int(predicted.sum()),) or margin.shape != count.shape
                or count.dtype != np.uint8 or np.any(count == 0) or np.any(count > exp.W)
                or margin.dtype != np.int8 or np.any(margin == -128)):
            raise ValueError("invalid sparse forecast values")
        votes = np.zeros(predicted.shape, dtype=np.uint8)
        votes[predicted] = count
        gaps = np.full(predicted.shape, -128, dtype=np.int8)
        gaps[predicted] = margin
    if (np.any(votes.sum(axis=-1) != exp.W*exp.K) or np.any(gaps[0][predicted[0]] < 0)
            or np.any(demand.sum(axis=-1) < exp.K) or np.any(demand.sum(axis=-1) > exp.W*exp.K)):
        raise ValueError("invalid membership counts or native margin")
    for i, mode in enumerate(exp.MODES):
        for s, row in enumerate(rows):
            if int((demand[i, s] & ~initial).sum()) != row[mode]["cold_union"]:
                raise ValueError("saved demand disagrees with native counters")
    return initial, demand, votes, gaps


def best_extra(cost, slots):
    """Minimize pooled misses over fixed per-layer allocations of the extra slots."""
    if (cost.ndim != 2 or not cost.shape[0] or type(slots) is not int
            or not 0 <= slots < cost.shape[1] or cost.dtype.kind not in "iu" or (cost < 0).any()):
        raise ValueError("invalid per-layer integer cost table")
    dp = {0: (0, [])}
    for row in cost:
        dp = {s: min((dp[s-k][0] + int(row[k]), dp[s-k][1] + [k])
                     for k in range(s+1) if s-k in dp) for s in range(slots+1)}
    return dp[slots]


def layouts(demand, initial):
    """All predictors face the same chronological LFU cache. Only actual demands update it."""
    with np.load(quality.GRID, allow_pickle=False) as data:
        order = np.argsort(-data["train_counts"], axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    caps = initial.sum(axis=1, keepdims=True)
    if not np.array_equal(rank < caps, initial) or caps.max()+LIMIT > exp.E:
        raise ValueError("cannot extend this initial roster")
    extra = []
    for j in range(LIMIT+1):
        mask = rank < caps+j
        counts = np.stack([hist.block_cache.replay(x, mask)["lfu"] for x in demand])
        extra.append(counts.sum(axis=1))
        if not j:
            before = np.stack([pf.lfu_residents(x, mask) for x in demand])
            if not np.array_equal(counts, (demand & ~before).sum(axis=-1)):
                raise RuntimeError("different LFU implementation changed demand costs")
    costs = np.stack(extra, axis=2)
    alternatives = {}
    for slots in exp.PLAN["slots"]:
        _, alloc = best_extra(costs[:exp.FIT].sum(axis=0), slots)
        oracle, hindsight = best_extra(costs[exp.FIT:].sum(axis=0), slots)
        test = costs[exp.FIT:, np.arange(exp.L), alloc].sum(axis=1)
        alternatives[str(slots)] = dict(pilot_allocation=alloc, misses_by_span=test.tolist(),
                                        total=int(test.sum()), hindsight_allocation=hindsight,
                                        hindsight_total=oracle)
    return before, alternatives


def fit(cells, offered, hits):
    """Shrink per-layer estimates to pooled rates, using only calibration data."""
    n_layers = cells.shape[-2]
    if cells.shape != offered.shape or offered.shape != hits.shape:
        raise ValueError("calibration geometry differs")

    def tab(mask):
        flat = np.broadcast_to(np.arange(n_layers)[:, None] * N_CELLS, cells.shape)
        return np.bincount(cells[mask] + flat[mask], minlength=n_layers*N_CELLS).reshape(n_layers, N_CELLS)

    n = tab(offered)
    pos = tab(offered & hits)
    mean = (pos.sum(axis=0) + 1) / (n.sum(axis=0) + 2)
    return (pos + 16*mean) / (n + 16)


def top(scores, available, missing, slots=LIMIT):
    """Stable top-B before observing labels. Return ranked scores and ex-post hit flags."""
    rank = np.argsort(-np.where(available, scores, -np.inf), axis=-1, kind="stable")[..., :slots]
    values = np.take_along_axis(np.where(available, scores, -np.inf), rank, axis=-1)
    success = np.take_along_axis(missing, rank, axis=-1) & np.isfinite(values)
    return values, success


def propose(demand, before, votes, gaps):
    cold = demand[:, :, 1:] & ~before[:, :, 1:]
    free = ~before[:, :, 1:]
    exists = (votes > 0) & free
    cells = (np.searchsorted(BINS, gaps, side="right") * 3 +
             np.clip(votes.astype(np.int32)-1, 0, 2)).astype(np.uint8)
    table = fit(cells[:exp.FIT], exists[:exp.FIT], cold[:exp.FIT])
    recent, upstream = (np.stack(a) for a in zip(*(pf.history_scores(d) for d in demand)))
    return {
        "recent": top(recent, (recent > 0) & free, cold),
        "upstream": top(upstream, (upstream > 0) & free, cold),
        "margin": top(gaps.astype(np.int32)*(exp.W+1) + votes, exists, cold),
        "probability": top(table[np.arange(exp.L-1)[:, None], cells], exists, cold),
        # An unattainable upper bound with perfect foresight, still no lead at layer zero.
        "foresight": top(cold.astype(np.int32), cold, cold),
    }


def threshold(values, success, past_demand, rate):
    """Least restrictive equal-score threshold meeting a pooled calibration waste target."""
    valid = np.isfinite(values)
    failed = np.sort(values[valid & ~success])[::-1]
    budget = int(past_demand) * rate // 100
    return None if len(failed) <= budget else float(failed[budget])


def simulate(base, values, success, rate, cutoff=None):
    """Visit every layer. Clip the candidate prefix before charging outcomes.

    Optimized batch equivalent of StagingBudget, with per-span resets.
    Checks the bound at dispatch as well as settlement. Omit rate only
    for the uncapped diagnostic.
    """
    if (base.ndim != 2 or values.ndim != 3 or success.shape != values.shape or success.dtype != np.bool_
            or values.shape[:2] != (base.shape[0], base.shape[1]-1) or values.shape[-1] == 0
            or base.dtype.kind not in "iu" or (base < 0).any()
            or (rate is not None and (type(rate) is not int or rate < 0))
            or np.any(values[:, :, :-1] < values[:, :, 1:]) or np.isnan(values).any()
            or (success & ~np.isfinite(values)).any() or (success.sum(-1) > base[:, 1:]).any()):
        raise ValueError("invalid replay counts or rankings")
    offered = np.isfinite(values) if cutoff is None else values > cutoff
    sizes = np.pad(offered.sum(axis=2), ((0, 0), (1, 0))).ravel().tolist()
    useful = np.pad(success.cumsum(axis=2), ((0, 0), (1, 0), (1, 0))).reshape(-1, values.shape[2]+1).tolist()
    total = wasted = covered = limited = 0
    for u, size, flags in zip(base.ravel().tolist(), sizes, useful):
        if rate is None:
            take = size
        else:
            credit = total * rate // 100 - wasted
            if credit < 0:
                raise AssertionError("spent more than accrued")
            take = min(size, credit)
        limited += size-take
        wasted += take - flags[take]
        covered += flags[take]
        total += u
        if rate is not None and wasted > total * rate // 100:
            raise AssertionError("prefix budget exceeded")
    return dict(demand=total, covered=covered, wasted=wasted, withheld=limited,
                exposed=total-covered, transfers=total+wasted)


def aggregate(rows, permanent):
    sums = {k: sum(r[k] for r in rows) for k in rows[0]}
    n, h, w = (sums[k] for k in ("demand", "covered", "wasted"))
    limit = permanent["hindsight_total"]
    a, b = (np.array([r[k] for r in rows], float) for k in ("covered", "demand"))
    draws = np.random.default_rng(stats.BOOT_SEED).integers(0, len(rows), (stats.BOOT_REPS, len(rows)))
    ci = np.quantile(a[draws].sum(axis=1) / b[draws].sum(axis=1), [.025, .975])
    return dict(total=sums, coverage=h/n, coverage_ci95=ci.tolist(), extra=w/n,
                fraction_useful=h/(h+w) if h+w else None,
                saved_versus_hindsight=limit-sums["exposed"],
                spans=[[r[k] for k in ("demand", "covered", "wasted", "withheld")] for r in rows])


def study(demand, initial, votes, gaps):
    before, permanent = layouts(demand, initial)
    base = (demand & ~before).sum(axis=-1)
    ranked = propose(demand, before, votes, gaps)
    results = []
    for slots in exp.PLAN["slots"]:
        for name in (*ranked, "selective"):
            values, success = ranked["probability" if name == "selective" else name]
            for rate in (None, *exp.PLAN["waste_per_hundred"]):
                if rate is None and name == "selective":
                    continue
                cutoff = None
                if name == "selective":
                    cutoff = threshold(values[:exp.FIT, ..., :slots], success[:exp.FIT, ..., :slots],
                                       base[:exp.FIT].sum(), rate)
                rows = [simulate(n, v[..., :slots], h[..., :slots], rate, cutoff) for n, v, h in
                        zip(base[exp.FIT:], values[exp.FIT:], success[exp.FIT:])]
                results.append(dict(slots=slots, policy=name, rate_pct=rate, strict_cutoff=cutoff,
                                    **aggregate(rows, permanent[str(slots)])))
    for row in results:
        maximum = next(v for v in results if v["slots"] == row["slots"] and v["policy"] == "foresight"
                       and v["rate_pct"] == row["rate_pct"])
        if any(r[1] > u[1] or u[2] != 0 for r, u in zip(row["spans"], maximum["spans"])):
            raise AssertionError("exceeded full-foresight bound")
    return {"base_demand": int(base[exp.FIT:].sum()), "permanent": permanent, "comparisons": results}


def evaluate(report, archive):
    raw = json.loads(report.read_text())
    mask, need, counts, gaps = load(raw, archive)
    return {
        "model": raw["model"], "plan": exp.PLAN, "schedule": raw["span_schedule"],
        "native_gate_checks": raw["native_consistency_checks"], "initial_slots": int(mask.sum()),
        "evidence": "CPU replay on teacher-forced demand recorded with one-layer predictions. "
                    "Coverage assumes timely completion. No physical transfers or speed measurement.",
        "span_fields": ["demand", "covered", "wasted", "withheld"],
        "intervals": {"unit": "test span", "seed": stats.BOOT_SEED, "draws": stats.BOOT_REPS},
        "policies": {mode: study(need[i], mask, counts[i], gaps[i]) for i, mode in enumerate(exp.MODES)},
        "sha256": {p.name: quality.digest(p.read_bytes()) for p in
                   (report, archive, Path(pf.__file__), Path(hist.block_cache.__file__), Path(__file__))},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=exp.REPORT)
    ap.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(evaluate(args.report, args.archive), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

