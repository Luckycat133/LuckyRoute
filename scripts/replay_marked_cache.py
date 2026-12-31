#!/usr/bin/env python3
"""Expected spare-slot marking cost on fixed verifier traces, without Monte Carlo."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.marked_cache import MarkedState
from scripts import audit_epochs as audit

LEVELS = (1, 4, 6, 42)


def measure(calls, order, cap, slack, carry, seed=3901):
    state = MarkedState.start(order, cap, slack)
    rng = np.random.default_rng(seed)
    totals = np.zeros((len(cap), slack+1), dtype=np.int64)
    repair = np.zeros(len(cap), dtype=np.int64)
    for step in calls:
        plan = state.preview(step.carry if carry else step.reset, rng)
        totals[np.arange(len(cap)), plan.expected_denominator] += plan.expected_numerator
        state, extra = plan.finish(step.kept)
        repair += extra
    return [sum(Fraction(int(row[d]), d) for d in range(1, slack+1)) for row in totals], repair


def study(directory, mode, order):
    carry = audit.live.settings(mode)[0]
    prompts = {}

    def add(name, calls, hot):
        cap = hot.sum(1)
        if not np.array_equal(order.argsort(1) < cap[:, None], hot):
            raise AssertionError("initial cache and frequency ranking disagree")
        results = {}
        for s in LEVELS:
            demand, repair = measure(calls, order, cap, s, carry)
            n = int(repair.sum())
            results[str(s)] = dict(demand=str(sum(demand)), repairs=n, total=str(sum(demand)+n))
        prompts[name] = results

    recorded = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=add)[0]
    totals = {}
    for s in map(str, LEVELS):
        parts = [v[s] for v in prompts.values()]
        demand = sum(Fraction(q["demand"]) for q in parts)
        n = sum(q["repairs"] for q in parts)
        totals[s] = dict(demand=str(demand), repairs=n, total=str(demand+n))
    return dict(calls=recorded["totals"]["calls"], counts=totals, prompts=prompts)


def run(directory=audit.live.DEFAULT_DIR):
    blocks = audit.live.numeric.serving_pilot()[0].astype(np.float64)
    order = np.argsort(-blocks, axis=1, kind="stable")
    return dict(evidence="Exact expectations on fixed lists and accepted lengths. CPU simulation.",
                routing="Strict committed LRU. Preserve marked spare IDs before sampling unmarked survivors.",
                traces={mode: study(directory, mode, order) for mode in audit.live.MODES})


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

