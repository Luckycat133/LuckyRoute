#!/usr/bin/env python3
"""Replay eviction prices on the same measured reference requests and priorities."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import eviction_duration, eviction_forecast, interval_guard, victim_order as order
from luckyroute._safety import atomic_write_text
from scripts import bench_victim_order as study, summarize_pin_serving as audit

physical = study.physical


def replay(calls, ranks, config, blocks, table, limit, *, policy_factory=None):
    """Scores see earlier demands, this demand and the current reference order only."""
    initial = [e.initial for e in calls[0][2]]
    caps = config["caps"]
    if policy_factory is None:
        guards = {name: interval_guard.IntervalGuard(initial, caps, limit) for name in order.RULES}
        policy_names = order.RULES
    else:
        guards = policy_factory(initial, caps, limit)
        policy_names = tuple(guards.keys())
    history = eviction_forecast.History(blocks, config["hot"])
    counts = {name: dict(saved=0, favorable=0, unfavorable=0, worst_interval=0, peak=0,
                         opened=0, area=0, released=0, within_two=0, remaining=0)
              for name in policy_names}
    openings = {name: [] for name in policy_names}
    reference = 0
    flags = [0]*3
    if len(calls) != len(ranks):
        raise ValueError("incomplete rank sequence")
    for t, (_, _, events) in enumerate(calls):
        if len(ranks[t]) != len(caps) or len(events) != len(caps):
            raise ValueError("incomplete visit sequence")
        prior = table[history.buckets()].tolist()
        seen = np.zeros_like(config["hot"])
        for l, event in enumerate(events):
            demand, victims = set(event.ids), set(event.victims)
            seen[l, list(demand)] = True
            flag, ids = ranks[t][l]
            flags[flag] += 1
            reference += event.counters[1]
            for name, guard in guards.items():
                actual, ref = guard.caches(l)
                survivors = ref-demand-victims
                if policy_factory is None:
                    costs, premium = order.prices(prior[l], ids, survivors, name)
                    step = guard.visit(l, demand, victims, values=costs, premium=premium)
                else:
                    step = guard.decide(l, demand, victims, prior[l], ids, history.last[l])
                new = step.victims & survivors
                if (step.reference_misses != event.counters[1] or step.new_displacements != len(new)
                        or step.excess + step.displaced > limit):
                    raise ValueError("inconsistent reference charges or interval guard")
                openings[name].extend((t, l, e) for e in new)
                c = counts[name]
                c["saved"] += step.reference_misses - step.misses
                c["favorable"] += len(demand & (actual-ref))
                c["unfavorable"] += len(demand & (ref-actual))
                c["worst_interval"] = max(c["worst_interval"], step.excess)
                c["peak"] = max(c["peak"], step.excess + step.displaced)
                if l+1 == len(caps):
                    c["area"] += step.displaced
        history.observe(seen)

    # The future stream is used only after the final decision.
    _, demands, evicted = eviction_duration.events(calls, config["hot"].shape)
    _, paid, life = eviction_duration.labels(demands, evicted, len(calls))
    for name, opened in openings.items():
        c = counts[name]
        c["opened"] = len(opened)
        c["misses"] = reference - c["saved"]
        for idx in opened:
            if idx[0]+life[idx] == len(calls):
                c["remaining"] += 1
            elif not paid[idx]:
                c["released"] += 1
                c["within_two"] += int(life[idx] <= 2)
        if (c["opened"] != c["released"] + c["remaining"] + c["unfavorable"]
                or c["area"] != sum(int(life[idx]) for idx in opened)
                or c["saved"] != c["favorable"] - c["unfavorable"]):
            raise ValueError("inconsistent hole durations or realized savings")
    return dict(reference=reference, flags=flags, calls=len(calls), policies=counts)


def validate(data, traces, plan, *, partial=False, pilot=False, policy_factory=None):
    cfg = audit._manifest(data["manifest"], plan, pilot, experiment=study)
    todo = physical.partition.counter.validate_progress(data, plan, data["manifest"])
    if not data["runs"] or (todo and not partial):
        raise ValueError("missing ordinary runs")
    blocks = study.numeric.serving_pilot()[0]
    table = np.asarray(study.previous.source.read_plan()["table"])
    records, members = {}, set()
    for i, run in enumerate(data["runs"]):
        items = plan["blocks"][i]["items"]
        manifest = dict(data["manifest"], phase=i, items=items, order=["plain"])
        audit.numeric._check_half(dict(complete=True, manifest=manifest, runs=[run]), i,
                                  [it["index"] for it in items], expected_order=["plain"])
        for key, row in run["prompts"].items():
            path = physical.member(i, "plain", key)
            rank_path = path+".ranks"
            members.update((path, rank_path))
            raw = traces.get(rank_path)
            if key in records or not raw or study.numeric.digest(raw) != row["ranks_sha256"]:
                raise ValueError("duplicate question or wrong priorities")
            ranks = order.decode(raw, row["mtp_cycles"], len(cfg["caps"]))

            def inspect(arm, calls, config):
                return replay(calls, ranks, config, blocks, table, plan["interval_limit"],
                              policy_factory=policy_factory)

            checked = audit._request(traces.get(path), row, cfg, "plain", (), inspect)
            rec = checked["inspection"]
            if rec["reference"] != checked["stats"]["misses"]:
                raise ValueError("incorrect reference totals")
            records[key] = rec
    if members != set(traces):
        raise ValueError("unmatched trace members")
    return records


def summarize(data, traces, plan, *, pilot=False, policy_factory=None, methods=None, primary=None):
    results = validate(data, traces, plan, pilot=pilot, policy_factory=policy_factory)
    policy_names = tuple(methods) if methods is not None else order.RULES
    baseline = "fixed" if "fixed" in policy_names else policy_names[0]
    totals, contrasts = {}, {}
    for name in policy_names:
        stats = [record["policies"][name] for record in results.values()]
        totals[name] = {k: (max if k in ("peak", "worst_interval") else sum)(s[k] for s in stats)
                        for k in stats[0]}
        if name == baseline:
            continue
        delta = {k: r["policies"][name]["misses"]-r["policies"][baseline]["misses"]
                 for k, r in results.items()}
        groups = [sum(delta[str(i["index"])] for i in group["items"]) for group in plan["blocks"]]
        signs = Counter((v > 0)-(v < 0) for v in delta.values())
        contrasts[name] = dict(change=sum(groups), groups=groups, fewer=signs[-1], more=signs[1], tied=signs[0])
    return dict(frozen=study.FROZEN, pilot=pilot,
                primary=study.PRIMARY if primary is None else primary,
                questions=len(results),
                reference=sum(r["reference"] for r in results.values()),
                calls=sum(r["calls"] for r in results.values()),
                flags=[sum(r["flags"][j] for r in results.values()) for j in range(3)],
                limit=plan["interval_limit"], totals=totals, contrasts=contrasts, per_request=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = summarize(*physical.read(args.input), study.read_plan(pilot=args.pilot), pilot=args.pilot)
    output = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + chr(10)
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")
