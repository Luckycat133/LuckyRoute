#!/usr/bin/env python3
"""Price restoring committed LRU state after serving real verifier demands.

The selected lists are frozen. The simulation uses one independent cache
per layer. Every first-pass and repair read costs one slot. It does not
estimate model quality, latency or a new policy's own demand trajectory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import block_cache, cache_restore as restore
from luckyroute._safety import atomic_write_text
from luckyroute.joint_allocator import solve_generic_joint_allocation
from scripts import audit_epochs as audit

MAX = (audit.W-1)*audit.cap.K
LEVELS = (0, 1, 4, 6, MAX)


def allocate(cost, slots):
    """Spend an exact model-wide slack budget. Optimize repair reads only."""
    table = [[(s, 0., 0., int(x)) for s, x in enumerate(row)] for row in cost]
    alloc, _ = solve_generic_joint_allocation(table, slots, 0., [1.]*len(cost),
                                               cap_bounds=(0, cost.shape[1]-1))
    return np.asarray(alloc, dtype=np.int64)


def evaluate(calls, initial, ranking, carry, levels=LEVELS, maximum=MAX):
    cap = initial.sum(1)
    if (min(cap) < maximum+audit.cap.K or np.any((ranking.argsort(1) < cap[:, None]) != initial)):
        raise ValueError("initial state disagrees with priority or has insufficient capacity")
    layers = np.arange(len(initial))[:, None]
    order = ranking
    configs = {f"reserved_{s}": (s, 0) for s in levels}
    configs.update({f"deferred_{s}": (0, s) for s in levels if s})
    caches = {key: initial.copy() for key in configs}
    totals = {key: dict(demand=0, repairs=0, peak_call_repairs=0, calls_with_repairs=0,
                        predicted_cold=0, missing_hot=0, peak_missing=0) for key in configs}
    observed = np.zeros((len(cap), maximum+1), dtype=np.int64)
    worst = np.zeros_like(observed)
    deferred = np.zeros_like(observed)
    stream = []
    reads = kept_rows = verified = 0
    entry = order.argsort(1)

    for step in calls:
        first, kept = step.first, step.kept
        selected = step.carry if carry else step.reset
        if (not 1 <= kept <= len(first) <= audit.W or selected.shape != first.shape
                or selected.shape[1:] != (len(cap), audit.cap.K)):
            raise ValueError("inconsistent verifier geometry")
        demand = np.zeros_like(initial)
        demand[layers, selected] = True
        stream.append(demand)
        reads += int(demand.sum())
        kept_rows += kept
        verified += len(selected)
        # Compute all possible successors before observing the true prefix.
        tentative = []
        for choices in selected:
            order = restore.move_to_front(order, choices)
            tentative.append(order)
        ranks = np.stack(tentative).argsort(axis=2)
        plans = {key: restore.reserve(caches[key], demand, ranks < (cap-s)[:, None], tolerance=b)
                 for key, (s, b) in configs.items()}
        order = tentative[kept-1]
        current = restore.repair_curve(order, demand, cap, maximum)
        bound = restore.repair_curve(tentative[0], demand, cap, maximum)
        if (np.any(current > bound) or bound[:, -1].any() or np.any(np.diff(current, axis=1) > 0)):
            raise AssertionError("invalid refill curve")
        observed += current
        worst += bound
        deferred += np.maximum(current[:, :1]-np.arange(maximum+1), 0)
        for key, plan in plans.items():
            s, b = configs[key]
            logical = entry < (cap-s)[:, None]
            prior = logical & ~caches[key]
            cold = (demand & ~logical).sum(1)
            after, refill = plan.finish(kept)
            absent = ((ranks[kept-1] < (cap-s)[:, None]) & ~after).sum(1)
            if (not np.array_equal(refill, np.maximum(current[:, s]-b, 0))
                    or np.any(after.sum(1) != cap) or np.any(absent > b)):
                raise AssertionError("placement failed to realize the lower bound")
            if (np.any(current[:, s] > cold)
                    or np.any(plan.loads+refill+absent > cold+current[:, s]+prior.sum(1))):
                raise AssertionError("amortized admission bound failed")
            caches[key] = after
            row = totals[key]
            row["predicted_cold"] += int(cold.sum())
            row["missing_hot"] += int((prior & demand).sum())
            row["peak_missing"] = max(row["peak_missing"], int(absent.max()))
            row["demand"] += int(plan.loads.sum())
            n = int(refill.sum())
            row["repairs"] += n
            row["peak_call_repairs"] = max(row["peak_call_repairs"], n)
            row["calls_with_repairs"] += int(n > 0)
        entry = ranks[kept-1]
    if not verified:
        raise ValueError("empty verifier trace")
    ordinary = block_cache.replay(np.stack(stream), initial)
    floor = int(ordinary["offline"].sum())
    if (np.any(deferred > observed)
            or any(row["demand"]+row["repairs"] < floor for row in totals.values())):
        raise AssertionError("inconsistent restoration or offline bound")
    report = dict(calls=len(calls), verified=verified, retained=kept_rows, requested=reads,
                  lru=int(ordinary["lru"].sum()), offline=floor, counts=totals)
    return report, observed, worst, deferred


def held_out(curves, per_layer):
    """Fit on every other prompt within a single trajectory type."""
    if len(curves) < 2:
        raise ValueError("need another calibration prompt")
    total = sum(curves.values())
    n = len(total)
    idx = np.arange(n)
    result = {}
    for name, target in curves.items():
        fitting = total-target
        slack = allocate(fitting, n*per_layer)
        if slack.sum() != n*per_layer or fitting[idx, slack].sum() > fitting[:, per_layer].sum():
            raise AssertionError("inconsistent allocation")
        result[name] = dict(slack=slack.tolist(), uniform=int(target[:, per_layer].sum()),
                            adapted=int(target[idx, slack].sum()))
    return dict(slots=n*per_layer, prompts=result,
                **{k: sum(v[k] for v in result.values()) for k in ("uniform", "adapted")})


def study(directory, mode, order):
    carry, _ = audit.live.settings(mode)
    detail, actual, upper, deferred = {}, {}, {}, {}

    def add(name, calls, initial):
        detail[name], actual[name], upper[name], deferred[name] = evaluate(calls, initial, order, carry)

    recorded = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=add)[0]
    summary = {key: sum(v[key] for v in detail.values())
               for key in ("calls", "verified", "retained", "requested", "lru", "offline")}
    for k, orig in (("calls", "calls"), ("verified", "verified"), ("retained", "kept")):
        if summary[k] != recorded["totals"][orig]:
            raise AssertionError("different verifier population")
    totals = {}
    for s in next(iter(detail.values()))["counts"]:
        parts = [v["counts"][s] for v in detail.values()]
        totals[s] = {k: (max if k.startswith("peak") else sum)(p[k] for p in parts) for k in parts[0]}
        totals[s]["total"] = totals[s]["demand"]+totals[s]["repairs"]
    summary["counts"] = totals
    for name, d in (("actual", actual), ("anchor", upper), ("deferred", deferred)):
        curve = sum(d.values())
        summary[name+"_curve"] = curve.sum(0).tolist()
        summary[name+"_zero_by_layer"] = (curve > 0).sum(1).tolist()
    return dict(summary=summary, prompts=detail,
                held_out={s: held_out(actual, s) for s in (1, 4, 6)},
                deferred_held_out={s: held_out(deferred, s) for s in (1, 4, 6)})


def run(directory=audit.live.DEFAULT_DIR):
    blocks = audit.live.numeric.serving_pilot()[0].astype(np.float64)
    order = np.argsort(-blocks, axis=1, kind="stable")
    return dict(evidence="CPU simulation on recorded selected lists. No prefill, latency or rerouting.",
                initial="physical slots filled by descending training block counts, then expert ID",
                logical="LRU over the retained rows, most recent first, preserving within-row order",
                physical="prioritize targets by survival, smaller IDs on ties",
                traces={m: study(directory, m, order) for m in audit.live.MODES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=audit.live.DEFAULT_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(run(args.directory), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
