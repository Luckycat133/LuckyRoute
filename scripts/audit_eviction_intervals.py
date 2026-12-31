#!/usr/bin/env python3
"""Bound robust savings and evaluate an exploratory causal price switch.

Inputs are the ordinary-arm reference decisions and the separate forecast
calibration. Each question is independent. The tightest bound reported is
the better of two relaxations per question, not a jointly attainable optimum.
With the exception of the marked hindsight control, the decisions do not
use future calls, including future evictions by the reference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import eviction_forecast as fc, physical_trace
from luckyroute._safety import atomic_write_text
from luckyroute.eviction_intervals import maximum_saves, return_intervals
from luckyroute.interval_guard import IntervalGuard
from scripts import bench_pin_serving as study, replay_eviction_forecast as base
from scripts import summarize_pin_serving as audit

LIMITS = (1, 4, 16, 64)
METHODS = ("fixed", "repeat", "switch", "hindsight")


def price(evictions, roster_evictions, limit, high):
    """Raise the premium during initialization or frequent roster evictions."""
    return high if evictions < limit or 2*roster_evictions >= evictions else base.PREMIUM


def decisions(calls, config, blocks, table, limits=LIMITS):
    caps, hot = config["caps"], config["hot"]
    initial = [e.initial for e in calls[0][2]]
    guards = {(k, mode): IntervalGuard(initial, caps, k) for k in limits for mode in METHODS}
    counts = {key: Counter() for key in guards}
    history = fc.History(blocks, hot)
    high = max(base.PREMIUM, int(table[history.buckets()].max()))
    seen = np.zeros((len(calls), *hot.shape), dtype=bool)
    visits = []
    for t, (_, _, events) in enumerate(calls):
        for layer, event in enumerate(events):
            demand = set(event.ids)
            seen[t, layer, list(demand)] = True
            visits.append((layer, demand, event.victims))
    future = fc.labels(seen)  # used ONLY for the hindsight control
    evictions = roster = reference = 0
    for t, (_, _, events) in enumerate(calls):
        scores = table[history.buckets()].tolist()
        labels = (future[t].astype(np.int64)*fc.SCALE).tolist()
        for layer, event in enumerate(events):
            demand = set(event.ids)
            reference += event.counters[1]
            evictions += len(event.victims)
            roster += sum(int(hot[layer, e]) for e in event.victims)
            for (k, mode), guard in guards.items():
                values = labels[layer] if mode == "hindsight" else scores[layer]
                premium = (price(evictions, roster, k, high) if mode == "switch"
                           else high if mode == "repeat" else base.PREMIUM)
                step = guard.visit(layer, demand, event.victims, values=values, premium=premium)
                if step.reference_misses != event.counters[1]:
                    raise ValueError("loader reference changed")
                c = counts[k, mode]
                c["saved"] += step.reference_misses-step.misses
                c["new_holes"] += step.new_displacements
                c["worst_interval"] = max(c["worst_interval"], step.excess)
                c["peak"] = max(c["peak"], step.excess+step.displaced)
                if mode == "switch":
                    c["high_price_evictions"] += len(event.victims)*(premium == high)
        history.observe(seen[t])
    pairs = return_intervals(visits)
    return dict(reference=reference, evictions=evictions, roster_evictions=roster, high=high,
                returns=len(pairs), by_limit={str(k): dict(
                    packing=maximum_saves(pairs, k),
                    **{name: dict(counts[k, name]) for name in METHODS}) for k in limits})


def certify(case, minimum):
    """Verify the bound per question before any pooling."""
    if not 0 <= minimum <= case["reference"]:
        raise ValueError("invalid unconstrained minimum")
    bound = case["reference"]-minimum
    if bound > case["returns"]:
        raise ValueError("more offline savings than returning evictions")
    prior = 0
    for k, row in sorted(case["by_limit"].items(), key=lambda pair: int(pair[0])):
        if not prior <= row["packing"] <= case["returns"]:
            raise ValueError("invalid interval maximum")
        prior = row["packing"]
        row["ceiling"] = min(bound, prior)
        for name in METHODS:
            c = row[name]
            if (not 0 <= c["worst_interval"] <= c["peak"] <= int(k)
                    or not -c["worst_interval"] <= c["saved"] <= row["ceiling"]):
                raise ValueError("savings or interval cap outside certified range")
    return dict(case, minimum=minimum)


def pooled(cases, groups):
    keys = [k for group in groups for k in group]
    if not keys or len(keys) != len(set(keys)) or set(keys) != cases.keys():
        raise ValueError("missing or overlapping groups")
    out = {key: sum(d[key] for d in cases.values())
           for key in ("reference", "minimum", "evictions", "roster_evictions", "returns")}
    summary = {}
    for k in next(iter(cases.values()))["by_limit"]:
        rows = {i: x["by_limit"][k] for i, x in cases.items()}
        summary[k] = row = {key: sum(r[key] for r in rows.values()) for key in ("packing", "ceiling")}
        for name in METHODS:
            gain = {i: r[name]["saved"]-r["fixed"]["saved"] for i, r in rows.items()}
            block = [sum(gain[i] for i in group) for group in groups]
            row[name] = dict(
                saved=sum(r[name]["saved"] for r in rows.values()),
                new_holes=sum(r[name]["new_holes"] for r in rows.values()),
                peak=max(r[name]["peak"] for r in rows.values()),
                worst_interval=max(r[name]["worst_interval"] for r in rows.values()),
                extra_saved_vs_fixed=sum(block), per_group=block,
                omit_one_group=[sum(block)-max(block), sum(block)-min(block)],
                wins=sum(x > 0 for x in gain.values()), losses=sum(x < 0 for x in gain.values()))
    return dict(out, by_limit=summary)


def summarize(data, spans, plan, calibration, *, pilot=False):
    checked = audit.validate(data, spans, plan, pilot=pilot, budgets=(0,))
    config = audit._manifest(data["manifest"], plan, pilot)
    blocks = study.numeric.serving_pilot()[0]
    table, meta = base.train(calibration, blocks, config["hot"])
    groups, cases = [], {}
    for run in data["runs"]:
        if run["mode"] != audit.PLAIN:
            continue
        groups.append(list(run["prompts"]))
        for key, row in run["prompts"].items():
            raw = spans[study.member(run["block"], audit.PLAIN, key)]
            (_, calls), = physical_trace.requests(
                raw, [row["mtp_cycles"]], caps=config["caps"], k=config["k"], experts=config["hot"].shape[1])
            ref = checked[audit.PLAIN][key]
            case = decisions(calls, config, blocks, table)
            if case["reference"] != ref["stats"]["misses"]:
                raise ValueError("reference demand accounting mismatch")
            cases[key] = certify(case, sum(ref["minimum"]["0"]))
    return dict(frozen=study.FROZEN, pilot=pilot, questions=len(cases), training=meta,
                low=base.PREMIUM, high=next(iter(cases.values()))["high"],
                totals=pooled(cases, groups), per_request=cases,
                scope="CPU replay on ordinary verifier demands. No prefill or time inference. "
                      "Price switch designed on two separate pilots. Hindsight uses true future labels. "
                      "The ceiling bounds savings under universal interval safety, not empirical excess alone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--input", type=Path, default=study.OUTPUT)
    parser.add_argument("--calibration", type=Path, default=ROOT/"artifacts/epochs_epoch.npz")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(*study.read(args.input), study.read_plan(pilot=args.pilot),
                       args.calibration, pilot=args.pilot)
    content = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, content)
    else:
        print(content, end="")
