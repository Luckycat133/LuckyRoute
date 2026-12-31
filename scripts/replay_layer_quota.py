#!/usr/bin/env python3
"""Learn local caps on missing residents under one shared interval limit.

Packing counts and active layers use an earlier, disjoint study. The score
table, price, demands, physical capacity and shared limit are held fixed.
Replay uses one independent ordinary verifier stream per question.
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

from luckyroute import eviction_forecast as fc, eviction_intervals, layer_quota as quota
from luckyroute._safety import atomic_write_text
from luckyroute.interval_guard import IntervalGuard
from scripts import (bench_forecast_serving as trial, bench_pin_serving as training,
                     replay_eviction_duration as dur)

TABLE = ROOT/"artifacts/layer_quota.json"
LIMIT, PREMIUM = 16, fc.SCALE//16
SELECTED = "extra"
PRIMARY = "Total verifier misses with one extra local slot per active layer minus shared only, global limit 16."
METHODS = ("shared", "tail", "split", "pool", "wide", SELECTED)


def profiles(gains, limit):
    """Separate local caps from a hard global limit on displacement and excess."""
    if len(gains) < limit:
        raise ValueError("the tail control requires at least one layer per unit")
    picked = quota.allocate(gains, limit)
    extra = tuple(x+int(x > 0) for x in picked)
    wide = quota.allocate(gains, sum(extra))
    tail = (0,)*(len(gains)-limit)+(1,)*limit
    return dict(tail=list(tail), split=list(picked), pool=list(picked),
                wide=list(wide), extra=list(extra))


def fit(path):
    _, _, payload = trial.hooks.plan()
    config = training.config(payload)
    layers = len(config["caps"])
    # The global guard never allows more than LIMIT holes in one layer.
    curves = np.zeros((layers, LIMIT+1), dtype=np.int64)
    count = 0
    for _, calls in dur.ordinary(path, training, config):
        visits = ((l, set(e.ids), e.victims) for _, _, events in calls for l, e in enumerate(events))
        curves += quota.curve(visits, layers, LIMIT)
        count += 1
    if count != training.SIZE*training.BLOCKS:
        raise ValueError("incomplete training population")
    return dict(training=training.FROZEN, test=trial.FROZEN, questions=count,
                limit=LIMIT, premium=PREMIUM, candidate=SELECTED, primary=PRIMARY,
                sources={Path(p).name: trial.numeric.digest(Path(p).read_bytes()) for p in
                         (quota.__file__, fc.__file__, eviction_intervals.__file__, path)},
                packing=curves.tolist(), quotas=profiles(curves, LIMIT))


def replay(calls, config, blocks, quotas, original):
    caps = config["caps"]
    init = [e.initial for e in calls[0][2]]
    history = fc.History(blocks, config["hot"])
    global_guards = {k: IntervalGuard(init, caps, LIMIT) for k in METHODS if k != "split"}
    local = [IntervalGuard([s], [c], q) for s, c, q in zip(init, caps, quotas["split"])]
    stats = {k: Counter() for k in METHODS}
    suffix, holes = Counter(), Counter()
    reference = 0
    for _, _, events in calls:
        scores = original[history.buckets()].tolist()
        seen = np.zeros_like(blocks, dtype=bool)
        for l, e in enumerate(events):
            need, victims = set(e.ids), set(e.victims)
            seen[l, list(need)] = True
            reference += e.counters[1]
            for name, counts in stats.items():
                split = name == "split"
                guard, idx = (local[l], 0) if split else (global_guards[name], l)
                a, b = guard.caches(idx)
                prices = scores[l]
                if name not in ("split", "shared"):
                    prices = quota.restrict(a, b, need, victims, quotas[name][l], prices, history.last[l])
                step = guard.visit(idx, need, victims, values=prices, premium=PREMIUM)
                after, target = guard.caches(idx)
                h = len(target-after)
                # Independently account on the interleaved stream for
                # every policy, even those with separate local guards.
                holes[name] += h-len(b-a)
                suffix[name] = max(0, suffix[name]+step.misses-step.reference_misses)
                if (name != "shared" and h > quotas[name][l]
                        or step.reference_misses != e.counters[1]
                        or not split and (holes[name] != step.displaced or suffix[name] != step.excess)
                        or holes[name]+suffix[name] > LIMIT):
                    raise ValueError("invalid reference, local cap or global invariant")
                counts["misses"] += step.misses
                counts["unfavorable"] += len(need & (b-a))
                counts["favorable"] += len(need & (a-b))
                counts["opened"] += step.new_displacements
                counts["worst_interval"] = max(counts["worst_interval"], suffix[name])
                counts["peak"] = max(counts["peak"], holes[name]+suffix[name])
        for name, counts in stats.items():
            counts["area"] += holes[name]
        history.observe(seen)
    for counts in stats.values():
        counts["saved"] = reference-counts["misses"]
    return dict(reference=reference, **{k: dict(c) for k, c in stats.items()})


def summarize(path, table, calibration):
    if json.dumps(table, sort_keys=True) != json.dumps(fit(calibration), sort_keys=True):
        raise ValueError("quota table mismatch")
    plan, old = trial.read_plan(), training.read_plan()

    def prompts(design):
        return {x["prompt_sha256"] for b in design["blocks"] + [design["pilot"]] for x in b["items"]}

    if prompts(plan) & prompts(old):
        raise ValueError("overlapping samples")
    quotas = table["quotas"]
    original = np.asarray(plan["table"])
    _, _, payload = trial.hooks.plan()
    config = training.config(payload)
    blocks = trial.numeric.serving_pilot()[0]
    expected_names = set(METHODS) | {"reference"}
    required_keys = {"misses", "saved", "favorable", "unfavorable", "opened", "area", "worst_interval", "peak"}
    per_request = {}
    for key, calls in dur.ordinary(path, trial, config):
        rec = replay(calls, config, blocks, quotas, original)
        if set(rec) != expected_names or key in per_request:
            raise ValueError("unexpected record keys")
        ref = rec["reference"]
        if type(ref) is not int or ref < 0:
            raise ValueError("reference must be int")
        for name in METHODS:
            row = rec[name]
            if set(row) != required_keys or any(type(v) is not int for v in row.values()):
                raise ValueError(f"bad keys for {name}")
            if row["saved"] != ref - row["misses"] or row["saved"] != row["favorable"] - row["unfavorable"]:
                raise ValueError(f"inconsistent savings for {name}")
            if not (0 <= row["worst_interval"] <= row["peak"] <= LIMIT):
                raise ValueError(f"interval/peak out of bounds for {name}")
            if not (0 <= row["unfavorable"] <= row["opened"] <= row["area"]):
                raise ValueError(f"hole accounting out of bounds for {name}")
        per_request[str(key)] = rec
    if len(per_request) != trial.SIZE * trial.BLOCKS:
        raise ValueError("unexpected question count")
    totals = {}
    for name in METHODS:
        rows = [rec[name] for rec in per_request.values()]
        totals[name] = {
            k: int((max if k in ("peak", "worst_interval") else sum)(r[k] for r in rows))
            for k in required_keys
        }
    contrasts = {}
    for name in METHODS:
        if name == "shared":
            continue
        changes = {k: rec[name]["misses"] - rec["shared"]["misses"] for k, rec in per_request.items()}
        groups = [sum(changes[str(x["index"])] for x in group["items"]) for group in plan["blocks"]]
        delta = sum(changes.values())
        if sum(groups) != delta or delta != totals[name]["misses"] - totals["shared"]["misses"]:
            raise ValueError(f"inconsistent paired comparison for {name}")
        contrasts[name] = {
            "change": int(delta),
            "groups": [int(g) for g in groups],
            "fewer": int(sum(x < 0 for x in changes.values())),
            "more": int(sum(x > 0 for x in changes.values())),
            "tied": int(sum(x == 0 for x in changes.values())),
            "omit_one_group": [int(delta - max(groups)), int(delta - min(groups))],
        }
    return {
        "scope": "CPU replay on measured ordinary verifier demands. No prefill or timing claim.",
        "training": training.FROZEN,
        "test": trial.FROZEN,
        "primary": PRIMARY,
        "candidate": SELECTED,
        "questions": len(per_request),
        "limit": LIMIT,
        "reference": int(sum(rec["reference"] for rec in per_request.values())),
        "per_request": per_request,
        "totals": totals,
        "contrasts": contrasts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=trial.OUTPUT)
    p.add_argument("--training", type=Path, default=training.OUTPUT)
    p.add_argument("--table", type=Path, default=TABLE)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = (fit(args.training) if args.fit else
              summarize(args.input, json.loads(args.table.read_bytes()), args.training))
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
