#!/usr/bin/env python3
"""Measure displacement durations with a separate calibration and evaluation set.

Train only on ordinary decisions in the protection study. Evaluate on
ordinary decisions in the independent forecast study. All changes here
are CPU replays within a single question's observed verifier calls.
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

from luckyroute import eviction_duration as duration, eviction_forecast as fc
from luckyroute._safety import atomic_write_text
from luckyroute.interval_guard import IntervalGuard
from scripts import (bench_forecast_serving as trial, bench_pin_serving as training,
                     summarize_pin_serving as audit)

TABLE = ROOT/"artifacts/eviction_duration.json"
LIMIT = 16
PRIMARY = "Loads under the duration price minus the status-only fixed price, limit 16."
METHODS = ("original", "pooled", "status", "competing", "duration", "free")


def ordinary(path, study, config):
    """Validate the full archive before analyzing a single policy."""
    data, traces = training.read(path)
    plan = study.read_plan()
    checked = audit.validate(data, traces, plan, experiment=study)["plain"]
    for b, group in enumerate(plan["blocks"]):
        for row in group["items"]:
            key = str(row["index"])
            raw = traces[training.member(b, "plain", key)]
            (_, calls), = training.trace.requests(raw, [checked[key]["stats"]["calls"]],
                                                   caps=config["caps"], k=config["k"],
                                                   experts=config["hot"].shape[1])
            yield key, calls


def fit(path):
    _, _, payload = trial.hooks.plan()
    config = training.config(payload)
    blocks = trial.numeric.serving_pilot()[0]
    counts = Counter()

    def samples():
        for key, calls in ordinary(path, training, config):
            counts["questions"] += 1
            counts["calls"] += len(calls)
            yield duration.events(calls, blocks.shape)
    estimate = duration.fit(blocks, config["hot"], samples())
    return dict(training=training.FROZEN, test=trial.FROZEN, counts=dict(counts),
                sources={Path(p).name: trial.numeric.digest(Path(p).read_bytes()) for p in
                         (duration.__file__, fc.__file__, path)},
                cells={k: v.tolist() for k, v in vars(estimate).items()},
                scale=fc.SCALE, horizon=duration.H, premium=duration.PREMIUM,
                limit=LIMIT, primary=PRIMARY)


def replay(calls, config, blocks, prices, original, limit=LIMIT):
    """One causal choice per policy and visit. Test every new hole after the run."""
    caps, hot = config["caps"], config["hot"]
    start, demands, victims = duration.events(calls, hot.shape)
    state = duration.State(blocks, hot, start)
    initial = [e.initial for e in calls[0][2]]
    guards = {name: IntervalGuard(initial, caps, limit) for name in METHODS}
    stats = {name: Counter() for name in guards}
    opened = {name: [] for name in guards}
    reference = 0
    for t, (_, _, events) in enumerate(calls):
        prior = original[state.history.buckets()].tolist()
        cells = state.advance(demands[t], victims[t])
        values = {name: price[cells].tolist() for name, price in prices.items()}
        values["original"] = prior
        for layer, event in enumerate(events):
            need = set(event.ids)
            reference += event.counters[1]
            for name, guard in guards.items():
                actual, ordinary_cache = guard.caches(layer)
                step = guard.visit(layer, need, event.victims, values=values[name][layer],
                                   premium=duration.PREMIUM if name == "original" else 0)
                new = step.victims & (ordinary_cache-set(event.victims))
                if (step.reference_misses != event.counters[1] or len(new) != step.new_displacements
                        or step.excess+step.displaced > limit):
                    raise ValueError("inconsistent reference, displacement or limit")
                opened[name].extend((t, layer, e) for e in new)
                c = stats[name]
                c["misses"] += step.misses
                c["unfavorable"] += len((ordinary_cache-actual) & need)
                c["favorable"] += len((actual-ordinary_cache) & need)
                c["worst_interval"] = max(c["worst_interval"], step.excess)
                c["peak"] = max(c["peak"], step.excess+step.displaced)
                if layer == len(caps)-1:
                    c["area"] += step.displaced

    # Full remaining lengths are only used for retrospective accounting.
    _, adverse, lifetimes = duration.labels(demands, victims, len(calls))
    for name, c in stats.items():
        events = opened[name]
        c["opened"] = len(events)
        c["saved"] = reference-c["misses"]
        if (sum(int(adverse[event]) for event in events) != c["unfavorable"]
                or sum(int(lifetimes[event]) for event in events) != c["area"]
                or c["saved"] != c["favorable"]-c["unfavorable"]):
            raise ValueError("hole lifetime accounting failed")
    return dict(reference=reference, **{name: dict(c) for name, c in stats.items()})


def summarize(path, table, calibration):
    if (table["training"] != training.FROZEN or table["test"] != trial.FROZEN
            or table["counts"]["questions"] != training.BLOCKS*training.SIZE
            or table["limit"] != LIMIT or table["primary"] != PRIMARY
            or table["scale"] != fc.SCALE or table["horizon"] != duration.H
            or table["premium"] != duration.PREMIUM):
        raise ValueError("wrong training data or cost definition")
    for p in (duration.__file__, fc.__file__, calibration):
        if table["sources"].get(Path(p).name) != trial.numeric.digest(Path(p).read_bytes()):
            raise ValueError("training source changed")
    est = duration.Estimates(**{k: np.asarray(v) for k, v in table["cells"].items()})
    prices = est.prices()
    plan, old = trial.read_plan(), training.read_plan()
    def prompts(design):
        return {x["prompt_sha256"] for b in design["blocks"]+[design["pilot"]] for x in b["items"]}
    if prompts(plan) & prompts(old):
        raise ValueError("overlapping samples")
    original = np.asarray(plan["table"])
    _, _, payload = trial.hooks.plan()
    config = training.config(payload)
    blocks = trial.numeric.serving_pilot()[0]
    cases = {key: replay(calls, config, blocks, prices, original) for key, calls in ordinary(path, trial, config)}
    totals = {}
    for name in METHODS:
        rows = [c[name] for c in cases.values()]
        totals[name] = {k: int((max if k in ("peak", "worst_interval") else sum)(d[k] for d in rows))
                        for k in rows[0]}
    changes = {k: c["duration"]["misses"]-c["status"]["misses"] for k, c in cases.items()}
    groups = [sum(changes[str(x["index"])] for x in group["items"]) for group in plan["blocks"]]
    delta = sum(changes.values())
    if (sum(groups) != delta or len(cases) != trial.SIZE*trial.BLOCKS
            or delta != totals["duration"]["misses"]-totals["status"]["misses"]):
        raise ValueError("inconsistent paired comparison")
    contrast = dict(change=delta, groups=groups, fewer=sum(x < 0 for x in changes.values()),
                    more=sum(x > 0 for x in changes.values()), tied=sum(x == 0 for x in changes.values()),
                    omit_one_group=[delta-max(groups), delta-min(groups)])
    return dict(primary=PRIMARY, training=training.FROZEN, test=trial.FROZEN, questions=len(cases),
                reference=sum(c["reference"] for c in cases.values()), totals=totals, limit=LIMIT,
                contrast=contrast, per_request=cases, scope="CPU replay on measured ordinary verifier demands. "
                "Price estimates from the 96 other questions. Area counts holes at call ends. "
                "No prefill or claims about server time, read volume or model quality.")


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
