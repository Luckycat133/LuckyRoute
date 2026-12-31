#!/usr/bin/env python3
"""Price a deviation from actual loader decisions on held-out fixed demands.

Fit only on eight earlier prompt traces and the arithmetic training counts.
Each simulated run starts from its own measured verifier entry occupancy.
No state, labels or budget cross request boundaries. This is a CPU replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import eviction_forecast as forecast, physical_trace
from luckyroute._safety import atomic_write_text
from luckyroute.interval_guard import IntervalGuard
from scripts import audit_epochs, bench_pin_serving as study, summarize_pin_serving as audit

LIMIT = 16
PREMIUM = forecast.SCALE // 16
PRIMARY = "forecast"
# Name, utility table, new displacement premium, extra loads allowed per interval.
POLICIES = (
    ("reference", "risk", 0, 0),
    ("roster", "hot", 0, LIMIT),
    ("training", "blocks", 0, LIMIT),
    ("recency", "last", 0, LIMIT),
    ("frequency", "count", 0, LIMIT),
    ("no_premium", "risk", 0, LIMIT),
    (PRIMARY, "risk", PREMIUM, LIMIT),
    ("one", "risk", PREMIUM, 1),
    ("four", "risk", PREMIUM, 4),
    ("sixty_four", "risk", PREMIUM, 64),
    ("unlimited", "risk", PREMIUM, None),
    ("unlimited_free", "risk", 0, None),
)


def train(path, blocks, hot):
    streams = []

    def record(_name, calls, mask):
        if not np.array_equal(hot, mask):
            raise ValueError("different logical mask in calibration")
        demand = np.zeros((len(calls), *hot.shape), dtype=bool)
        for t, c in enumerate(calls):
            for layer in range(len(hot)):
                demand[t, layer, c.carry[:, layer, :]] = True
        streams.append(demand)

    audit_epochs.load(path, "epoch", inspect_calls=record)
    if len(streams) != 8:
        raise ValueError("expected eight prompt sequences")
    table, meta = forecast.fit(blocks, hot, streams)
    return table, dict(meta, inputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       table_sha256=hashlib.sha256(table.astype("<u2").tobytes()).hexdigest())


def replay(calls, config, blocks, table, policies=POLICIES):
    caps, hot = config["caps"], config["hot"]
    initial = [e.initial for e in calls[0][2]]
    # At most one full cache of requests and one full cache of holes
    # per layer per call. This bound never restricts a feasible action.
    large = (len(calls)+1)*sum(caps)
    guards = {name: IntervalGuard(initial, caps, large if cap is None else cap)
              for name, _, _, cap in policies}
    history = forecast.History(blocks, hot)
    static = dict(hot=hot.astype(np.int64).tolist(), blocks=blocks.tolist())
    out = {name: Counter() for name in guards}
    demands = np.zeros((len(calls), *hot.shape), dtype=bool)
    risks = np.empty(demands.shape, dtype=np.int64)
    baseline = np.zeros(demands.shape[:2], dtype=np.int64)
    swaps = []
    for t, (_, _, events) in enumerate(calls):
        risks[t] = table[history.buckets()]
        values = dict(static, risk=risks[t].tolist(),
                      count=history.count.tolist(), last=history.last.tolist())
        seen = demands[t]
        for layer, event in enumerate(events):
            demand = set(event.ids)
            seen[layer, list(demand)] = True
            baseline[t, layer] = event.counters[1]
            for name, key, premium, limit in policies:
                if name == PRIMARY:
                    actual, reference = guards[name].caches(layer)
                step = guards[name].visit(layer, demand, event.victims,
                                          values=values[key][layer], premium=premium)
                if (step.reference_misses != event.counters[1]
                        or limit == 0 and step.victims != frozenset(event.victims)):
                    raise ValueError("reference disagrees with recorded loader")
                c = out[name]
                c["misses"] += step.misses
                c["new_holes"] += step.new_displacements
                c["worst_interval"] = max(c["worst_interval"], step.excess)
                c["peak_combined"] = max(c["peak_combined"], step.displaced+step.excess)
                if name == PRIMARY and step.new_displacements:
                    target = (reference-set(event.victims)) | demand
                    def order(e):
                        return (risks[t, layer, e], history.last[layer, e], e)
                    fallback = set(sorted(actual-target, key=order)[:len(step.victims)])
                    saved, lost = fallback-step.victims, step.victims-fallback
                    if (len(saved) != len(lost) or len(lost) != step.new_displacements
                            or min(map(order, saved))[0] <= max(map(order, lost))[0]+premium):
                        raise AssertionError("invalid override or insufficient margin")
                    swaps.append((t, layer, saved, lost))
        history.observe(seen)
    result = {name: dict(counts) for name, counts in out.items()}
    start = np.zeros_like(hot)
    for layer, ids in enumerate(initial):
        start[layer, list(ids)] = True
    for name, misses in forecast.independent(demands, start, caps, risks).items():
        prefix = np.cumsum(misses-baseline)
        worst = (prefix-np.minimum.accumulate(np.minimum(prefix, 0))).max()
        result[name] = dict(misses=int(misses.sum()), worst_interval=int(worst))
    # Score the recorded choices only after all policies finish this question.
    future = forecast.labels(demands)
    diagnostics = {}
    for i, tag in enumerate(("saved", "lost")):
        events = [(t, layer, e) for t, layer, *sets in swaps for e in sets[i]]
        diagnostics[tag] = dict(count=len(events), predicted_units=sum(int(risks[x]) for x in events),
                                reused=sum(int(future[x]) for x in events))
    result["diagnostics"] = diagnostics
    return result


def aggregate(cases, groups):
    keys = [k for g in groups for k in g]
    if not groups or len(keys) != len(set(keys)) or set(keys) != cases.keys():
        raise ValueError("incomplete or overlapping groups")
    reference = sum(v["reference"]["misses"] for v in cases.values())
    floor = sum(v["minimum"] for v in cases.values())
    totals = {}
    controls = [(k, None, None, None) for k in ("lru", "decay", "standalone")]
    for name, _, _, limit in POLICIES+tuple(controls):
        rows = [v[name] for v in cases.values()]
        delta = {k: v[name]["misses"]-v["reference"]["misses"] for k, v in cases.items()}
        block = [sum(delta[k] for k in group) for group in groups]
        change = sum(delta.values())
        peak = max(r.get("peak_combined", 0) for r in rows)
        if (sum(block) != change or limit is not None and peak > limit
                or any(v[name]["misses"] < v["minimum"] for v in cases.values())):
            raise ValueError("capacity, accounting or offline bound violated")
        totals[name] = dict(misses=reference+change, change=change, groups=block,
                            omit_one_group=[change-max(block), change-min(block)],
                            fewer=sum(d < 0 for d in delta.values()),
                            more=sum(d > 0 for d in delta.values()),
                            tied=sum(d == 0 for d in delta.values()),
                            request_range=[min(delta.values()), max(delta.values())],
                            new_holes=sum(r["new_holes"] for r in rows) if "new_holes" in rows[0] else None,
                            worst_interval=max(r["worst_interval"] for r in rows),
                            peak_combined=peak if "peak_combined" in rows[0] else None)
    audit_swaps = {side: {k: sum(v["diagnostics"][side][k] for v in cases.values())
                          for k in ("count", "predicted_units", "reused")}
                   for side in ("saved", "lost")}
    if any(group["count"] != totals[PRIMARY]["new_holes"] for group in audit_swaps.values()):
        raise ValueError("diagnostics differ from displaced counts")
    return dict(questions=len(cases), minimum=floor, totals=totals, diagnostics=audit_swaps)


def summarize(data, spans, plan, calibration, *, pilot=False):
    checked = audit.validate(data, spans, plan, pilot=pilot, budgets=(0,))
    config = audit._manifest(data["manifest"], plan, pilot)
    blocks = study.numeric.serving_pilot()[0]
    table, meta = train(calibration, blocks, config["hot"])
    groups, cases = [], {}
    for run in data["runs"]:
        if run["mode"] != audit.PLAIN:
            continue
        groups.append(list(run["prompts"]))
        for key, row in run["prompts"].items():
            raw = spans[study.member(run["block"], audit.PLAIN, key)]
            (_, calls), = physical_trace.requests(raw, [row["mtp_cycles"]], caps=config["caps"],
                                                  k=config["k"], experts=config["hot"].shape[1])
            values = replay(calls, config, blocks, table)
            ref = checked[audit.PLAIN][key]
            if values["reference"]["misses"] != ref["stats"]["misses"]:
                raise ValueError("reference misses changed")
            cases[key] = dict(values, minimum=sum(ref["minimum"]["0"]))
    return dict(**aggregate(cases, groups), frozen=study.FROZEN, pilot=pilot,
                primary=PRIMARY, training=meta, policies=POLICIES, per_request=cases,
                scope="CPU simulation. Fixed ordinary verifier demand and observed reference evictions. "
                      "No prefill, time, answer or physical drive claims. Limits reset per question. "
                      "Estimate a probability of future use, not the cost of an eviction.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--calibration", type=Path, default=ROOT/"artifacts/epochs_epoch.npz")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = summarize(*study.read(args.input), study.read_plan(pilot=args.pilot),
                       args.calibration, pilot=args.pilot)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

