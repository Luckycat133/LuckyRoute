#!/usr/bin/env python3
"""Replay optional physical protection on the unmodified loader's recorded decisions.

Start each question from its own measured first verifier occupancy. Within
the question share a single additive cap across layers and all contiguous
ranges of visits. Do not carry savings, evictions or guarantees across
questions. The ordinary trace supplies only the current reference victims.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text
from luckyroute.interval_guard import IntervalGuard
from luckyroute.pin_runtime import next_pins
from scripts import bench_pin_serving as runbook, summarize_pin_serving as study

LIMITS = (0, 1, 4, 16, 64, 256, None)


def replay(calls, config, limits=LIMITS):
    initial = [e.initial for e in calls[0][2]]
    caps = config["caps"]
    k = config["k"]
    cold = [frozenset((~row).nonzero()[0].tolist()) for row in config["hot"]]
    # No suffix can exceed this many misses. At most sum(caps) reference
    # entries can be displaced in addition to those already paid for.
    upper = sum(caps) + len(caps)*k*sum(width for width, _, _ in calls)
    guards = [IntervalGuard(initial, caps, upper if cap is None else cap) for cap in limits]
    counters = [Counter() for _ in limits]
    histories = [()] * len(caps)
    for _, kept, events in calls:
        for layer, event in enumerate(events):
            pins = histories[layer]
            demand = set(event.ids)
            for cap, guard, c in zip(limits, guards, counters):
                step = guard.visit(layer, demand, event.victims, pins=pins)
                if step.reference_misses != event.counters[1]:
                    raise ValueError("different reference demand accounting")
                if cap == 0 and (step.victims != frozenset(event.victims)
                                 or step.pin_misses != event.counters[5] or step.pin_victims != event.counters[8]):
                    raise ValueError("zero-cap identity failure")
                if cap is None and (step.pin_misses or step.pin_victims):
                    raise ValueError("full protection failure")
                c["misses"] += step.misses
                c["pin_misses"] += step.pin_misses
                c["pin_victims"] += step.pin_victims
                c["peak_displaced"] = max(c["peak_displaced"], step.displaced)
                c["worst_interval"] = max(c["worst_interval"], step.excess)
                c["peak_combined"] = max(c["peak_combined"], step.excess+step.displaced)
            histories[layer] = next_pins(pins, event.ids, cold[layer], k, kept, config["limit"])
    return {str(v) if v is not None else "unlimited": dict(c) for v, c in zip(limits, counters)}


def summarize(data, spans, plan, *, pilot=False):
    results = study.validate(data, spans, plan, pilot=pilot)
    config = study._manifest(data["manifest"], plan, pilot)
    cases = {}
    for run in data["runs"]:
        if run["mode"] != study.PLAIN:
            continue
        for key, row in run["prompts"].items():
            raw = spans[runbook.member(run["block"], study.PLAIN, key)]
            (_, calls), = study.trace.requests(raw, [row["mtp_cycles"]], caps=config["caps"],
                                              k=config["k"], experts=config["hot"].shape[1])
            cases[key] = replay(calls, config)
            for field in ("misses", "pin_misses", "pin_victims"):
                if cases[key]["0"][field] != results[study.PLAIN][key]["stats"][field]:
                    raise ValueError("reference replay mismatch")
    totals = {}
    for cap in next(iter(cases.values())):
        changes = [v[cap]["misses"] - v["0"]["misses"] for v in cases.values()]
        values = [v[cap] for v in cases.values()]
        aggregate = {k: (max if k.startswith(("peak", "worst")) else sum)(v[k] for v in values)
                     for k in values[0]}
        totals[cap] = dict(aggregate, fewer=sum(d < 0 for d in changes), more=sum(d > 0 for d in changes),
                           tied=changes.count(0), change=sum(changes), request_range=[min(changes), max(changes)])
    return dict(frozen=runbook.FROZEN, questions=len(cases), pilot=pilot,
                evidence="CPU replay with the ordinary loader's current reference eviction decisions. "
                         "One shared interval limit per request, fixed demands, no timing or prefill. "
                         "Unlimited is the same tie rule with no active cap, not the live protected engine.",
                totals=totals, per_request=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=runbook.OUTPUT)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = summarize(*runbook.read(args.input), runbook.read_plan(pilot=args.pilot), pilot=args.pilot)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

