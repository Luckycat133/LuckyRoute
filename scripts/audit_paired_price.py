#!/usr/bin/env python3
"""Check the two-row certificate on fixed inputs and compare with prior prices."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import paired_price as pair, finite_price as finite
from luckyroute._safety import atomic_write_text
from scripts import replay_continuation as rep, summarize_continuation as held

K, W = rep.K, rep.W


def check_prefixes(z, hot, k, fee, decision, bound):
    """Recompute every constrained row minimum and distinct prefix load."""
    width = k+2
    peak = 0.
    for stop in range(1, width+1):
        take = np.arange(len(z)) % width < stop
        current = pair.pricing.Decision(*(a[take] for a in decision))
        stats = pair.pricing.certificate(z[take], hot, current, fee, stop)
        cost, lb = stats["objective"], stats["lower"]
        if np.any(cost > bound*lb + 1.e-9):
            raise ArithmeticError("prefix charge certificate failed")
        ratios = np.divide(cost, lb, out=np.zeros_like(cost), where=lb > 1.e-12)
        peak = max(peak, float(ratios.max()))
    return stats, peak


def study(layers, evidence):
    results = {}
    for task, fee in rep.SCALES.items():
        opt = float(Fraction(evidence[task]["exact_cost"]))
        rows = {}
        for name, factor in (("two_phase", finite.schedule(K, W).ratio), ("paired", pair.schedule(K).ratio)):
            loss = loads = lower = blocks = 0
            peak = 0.
            for layer in layers:
                z, hot = rep.audit.prepare(layer, task == "augmented")
                route = (finite.route(z, hot, K, fee, W) if name == "two_phase" else pair.route(z, hot, K, fee))
                stats, worst = check_prefixes(z, hot, K, fee, route, float(factor))
                blocks += len(stats["loads"])
                loads += int(stats["loads"].sum())
                loss += float(stats["key_loss"].sum())
                lower += float(stats["lower"].sum())
                peak = max(peak, worst)
            total = loss + fee*loads
            if (not lower <= opt+1.e-7 or not opt <= total+1.e-7
                    or blocks != evidence[task]["search"]["blocks"]):
                raise ArithmeticError("offline objective or sample size is inconsistent")
            rows[name] = dict(blocks=blocks, checked_prefixes=blocks*W, loads=loads,
                              key_loss=loss, lower=lower, objective=total,
                              ratio=total/opt, max_prefix_over_positive_lower=peak)
        results[task] = dict(fee=fee, oracle=opt, policies=rows)
    return results


def evaluate(development_only=False):
    plan = pair.schedule(K)
    pilot = rep.trial.read(rep.trial.ARTIFACT)
    development = [(z[rep.LENGTH:], g[rep.LENGTH:], h) for z, g, h in pilot]
    results = ROOT/"benchmarks/results"
    reference = json.loads((results/"continuation_replay.json").read_text())
    data = dict(scope="CPU fixed keys, including all prefixes. No model output or timing.",
                k=K, width=W, cases=plan.verify(), bound=str(plan.ratio),
                first=str(plan.first), cumulative=str(plan.cumulative),
                prior_bound=str(finite.schedule(K, W).ratio),
                development=study(development, reference["evidence"]))
    if not development_only:
        report = json.loads(held.exp.REPORT.read_text())
        layers = held.samples(report, held.exp.ARCHIVE, held.quality.masks_and_penalties()[0])
        summary = json.loads((results/"continuation_summary.json").read_text())
        data["confirmation"] = study(layers, summary["cpu_fixed_inputs"]["evidence"])
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    raw = json.dumps(evaluate(args.development_only), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")

