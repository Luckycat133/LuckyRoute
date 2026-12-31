#!/usr/bin/env python3
"""Replay the timed rank implementation against every instrumented victim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute import ranked_runtime as ranked
from scripts import bench_forecast_serving as trial, summarize_pin_serving as audit


def check(calls, config, blocks, table, rule):
    """The captured requests include rejected inputs and true starting occupancy."""
    ranks = ranked.PackedRanks(blocks, config["hot"], table, rule)
    cache = [set(event.initial) for event in calls[0][2]]
    victims = misses = 0
    for _, _, events in calls:
        for lid, event in enumerate(events):
            need, slots = set(event.ids), cache[lid]
            missing = len(need-slots)
            count = max(0, len(slots)+missing-config["caps"][lid])
            if event.counters[1] != missing or count != len(event.victims):
                raise ValueError("changed load or replacement count")
            if count:
                key = ranks.layer(lid).__getitem__
                for recorded in event.victims:
                    selected = ranked.choose(slots, need, key, event.ids)
                    if selected != recorded:
                        raise ValueError("changed victim or tie order")
                    slots.remove(selected)
            slots.update(need)
            victims += count
            misses += missing
        ranks.observe([e.ids for e in events])
    return dict(calls=len(calls), misses=misses, victims=victims)


def summarize(path, pilot=False):
    plan = trial.read_plan(pilot=pilot)
    table = plan["table"]
    blocks = trial.numeric.serving_pilot()[0]

    def inspect(rule, calls, config):
        if rule != "plain":
            return check(calls, config, blocks, table, rule)

    rows = audit.validate(*trial.physical.read(path), plan, pilot=pilot, experiment=trial, inspect=inspect)
    arms = {}
    for mode in ("forecast", "roster"):
        items = [r["inspection"] for r in rows[mode].values()]
        arms[mode] = dict(requests=len(items), **{k: sum(x[k] for x in items) for k in items[0]})
    return dict(plan_sha256=trial.FROZEN, pilot=pilot, arms=arms,
                packed_source_sha256=trial.numeric.digest(Path(ranked.__file__).read_bytes()),
                scope="CPU replay of instrumented evictions. Checks every victim in order, "
                      "including ties. No timings inferred from the audit.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=trial.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    text = json.dumps(summarize(args.input, args.pilot), indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
