#!/usr/bin/env python3
"""Strict roster restoration and its offline cost on the measured verifier calls.

Fixed demand only. No prefill, timing, or closed-loop inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import block_cache, strict_cache
from luckyroute._safety import atomic_write_text
from scripts import audit_epochs as audit, replay_cache_restore as restore

LIMITS = tuple(range(9))+(16, restore.MAX)


def replay(rows, kept, initial, capacity, slack, *, hindsight):
    """The oracle knows the accepted length of every future call."""
    start = initial.argsort(1) < capacity[:, None]
    demand = np.zeros(len(capacity), np.int64)
    repairs = np.zeros_like(demand)
    order = initial
    serial = []
    for selected, m in zip(rows, kept):
        plan = strict_cache.preview(order, selected, capacity, slack)
        done = plan.finish(m)
        if hindsight:
            serial.extend((plan.demand, done.target))
        demand += plan.loads
        repairs += done.repairs
        order = done.order
    result = dict(demand=int(demand.sum()), repairs=int(repairs.sum()), total=int((demand+repairs).sum()))
    if hindsight:
        loads = block_cache.replay(np.stack(serial), start)["offline"]
        optimum = loads.sum(0)
        if (not np.array_equal(loads[1::2].sum(0), repairs) or np.any(optimum > demand+repairs)
                or np.any(demand > (slack+1)*(optimum-repairs))):
            raise AssertionError("restore count, optimality or competitive bound failed")
        result["offline"] = int(optimum.sum())
    return result, demand+repairs


def study(directory, mode, initial):
    carry = audit.live.settings(mode)[0]
    costs, totals = {}, {}

    def add(name, calls, hot):
        cap = hot.sum(1)
        if not np.array_equal(initial.argsort(1) < cap[:, None], hot):
            raise AssertionError("initial cache does not match the captured mask")
        rows = [c.carry if carry else c.reset for c in calls]
        kept = [c.kept for c in calls]
        totals[name] = {}
        fit = []
        last = None
        for slack in LIMITS:
            r, price = replay(rows, kept, initial, cap, slack, hindsight=slack in restore.LEVELS)
            totals[name][str(slack)] = r
            if slack <= 8:
                fit.append(price)
            if "offline" in r:
                if last is not None and r["offline"] > last:
                    raise AssertionError("relaxing a mandatory roster raised the optimum")
                last = r["offline"]
        costs[name] = np.stack(fit, axis=1)

    recorded = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=add)[0]
    curves = {str(s): {k: sum(v[str(s)][k] for v in totals.values())
                       for k in next(iter(totals.values()))[str(s)]} for s in LIMITS}
    return dict(calls=recorded["totals"]["calls"], counts=curves, prompts=totals,
                held_out={str(s): restore.held_out(costs, s) for s in (1, 4, 6)})


def run(directory=audit.live.DEFAULT_DIR):
    blocks = audit.live.numeric.serving_pilot()[0].astype(np.float64)
    initial = np.argsort(-blocks, axis=1, kind="stable")
    return dict(evidence="CPU simulation with mandatory committed LRU after each observed call.",
                physical="LRU on all selected rows. Then move the committed logical prefix to the front.",
                offline="Exact future-aware replacement on alternating demand and committed roster sets.",
                allocation="Fit total reads at 0..8 spare slots on all other prompts per trajectory.",
                traces={mode: study(directory, mode, initial) for mode in audit.live.MODES})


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

