#!/usr/bin/env python3
"""Reconcile live loads and audit every ranked choice on an independent sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import eviction_forecast as forecast, physical_trace
from luckyroute._safety import atomic_write_text
from scripts import bench_forecast_serving as trial, summarize_pin_serving as audit


def initial_mask(calls, shape):
    mask = np.zeros(shape, dtype=bool)
    for layer, e in enumerate(calls[0][2]):
        mask[layer, list(e.initial)] = True
    return mask


def simulate(calls, config, blocks, table, arm, *, initial=None, check=False):
    """Vectorized simultaneous replacement. Reconstruct, never use recorded choices to rank.

    Match the live victim order in addition to the load count. Even the
    same final set could reflect a different implementation of ties.
    """
    hot = config["hot"]
    if arm not in ("roster", "forecast"):
        raise ValueError("expected a ranked arm")
    cache = initial_mask(calls, hot.shape) if initial is None else initial.copy()
    caps = np.asarray(config["caps"])
    if cache.shape != hot.shape or cache.dtype != np.bool_ or np.any(cache.sum(1) > caps):
        raise ValueError("invalid starting occupancy")
    history = forecast.History(blocks, hot)
    total = 0
    for _, _, events in calls:
        demand = np.zeros_like(hot)
        for layer, e in enumerate(events):
            demand[layer, list(e.ids)] = True
        missing = (demand & ~cache).sum(1)
        count = np.maximum(0, cache.sum(1)+missing-caps)
        total += int(missing.sum())
        if count.any():
            risk = hot if arm == "roster" else table[history.buckets()]
            # Stable sorting leaves ID as the last tie break.
            order = np.lexsort((history.last, risk, ~cache | demand), axis=-1)
            lids, ranks = np.nonzero(np.arange(count.max()) < count[:, None])
            if check:
                for layer in np.flatnonzero(count):
                    if tuple(order[layer, :count[layer]]) != events[layer].victims:
                        raise ValueError("victim ranking does not match recorded choice")
            cache[lids, order[lids, ranks]] = False
        if check and any(e.counters[1] != m or len(e.victims) != n
                         for e, m, n in zip(events, missing, count)):
            raise ValueError("recorded misses or evictions disagree with independent replay")
        cache |= demand
        history.observe(demand)
    return total


def validate(data, traces, plan, *, partial=False, pilot=False, newest=False):
    blocks = trial.numeric.serving_pilot()[0]
    table = np.asarray(plan["table"])
    if not partial:
        fitted, meta = trial.fit()
        if meta != plan["training"] or not np.array_equal(fitted, table):
            raise ValueError("forecast does not reproduce from calibration")

    def inspect(arm, calls, config):
        if arm != "plain":
            simulate(calls, config, blocks, table, arm, check=True)
        return initial_mask(calls, config["hot"].shape)

    return audit.validate(data, traces, plan, pilot=pilot, newest=newest, partial=partial,
                          experiment=trial, inspect=inspect)


def changes(rows, plan, left, right):
    """Observed differences, all runs and questions, no selection by answer match."""
    keys = [[str(e["index"]) for e in b["items"]] for b in plan["blocks"]]
    first, second = rows[left], rows[right]

    def delta(key, field):
        return second[key]["stats"][field] - first[key]["stats"][field]

    def totals(group):
        a = sum(delta(k, "misses") for k in group)
        b = sum(delta(k, "engine_misses") for k in group)
        return dict(verifier=a, whole=b, other=b-a)

    per_group = list(map(totals, keys))
    per_position = [dict(d, **totals(group)) for d, group in
                    zip(audit.by_position(rows, plan, pair=(left, right)), zip(*keys))]
    return dict(**audit.compare(first, second), **totals(first), per_group=per_group,
                per_position=per_position)


def decompose(rows, traces, plan):
    """CPU-only accounting on ordinary demands, varying one input at a time.

    First rerank on the ordinary post-prefill state, then replace that
    state with the new worker's actual one, then compare with its live
    count. The last residual is a demand change, because live ranked
    choices have already been reproduced exactly.
    """
    _, _, payload = trial.hooks.plan()
    config = trial.physical.config(payload)
    blocks = trial.numeric.serving_pilot()[0]
    table = np.asarray(plan["table"])
    result = {arm: {} for arm in trial.ARMS[1:]}
    for b, group in enumerate(plan["blocks"]):
        for item in group["items"]:
            key = str(item["index"])
            plain = rows["plain"][key]
            raw = traces[trial.physical.member(b, "plain", key)]
            (_, calls), = physical_trace.requests(raw, [plain["stats"]["calls"]], caps=config["caps"],
                                                  k=config["k"], experts=config["hot"].shape[1])
            for arm, records in result.items():
                test = rows[arm][key]
                fixed = simulate(calls, config, blocks, table, arm)
                shifted = simulate(calls, config, blocks, table, arm, initial=test["inspection"])
                actual = test["stats"]["misses"]
                if ((plain["selected"] == test["selected"] and plain["partition"] == test["partition"]
                        and shifted != actual) or (plain["initial"] == test["initial"] and fixed != shifted)):
                    raise ValueError("replay changes on matching inputs")
                records[key] = dict(ranking=fixed-plain["stats"]["misses"],
                                    start=shifted-fixed, demand=actual-shifted)
    for arm, values in result.items():
        components = {k: sum(x[k] for x in values.values()) for k in ("ranking", "start", "demand")}
        result[arm] = dict(components=components, per_request=values)
    return result


def summarize(data, traces, plan, *, partial=False, pilot=False):
    rows = validate(data, traces, plan, partial=partial, pilot=pilot)
    out = dict(frozen=trial.FROZEN, complete=data["complete"], pilot=pilot, arms=len(data["runs"]))
    if partial:
        return out
    pairs = {(b+"_vs_"+a): changes(rows, plan, a, b) for a, b in
             (("plain", "forecast"), ("plain", "roster"), ("roster", "forecast"))}
    live = {a: audit._sum(values, "stats") for a, values in rows.items()}
    ordered = [b["order"] for b in plan["blocks"]]
    d = [x["verifier"] for x in pairs["forecast_vs_plain"]["per_group"]]
    exact = None if pilot else audit.randomization(ordered, d, arms=trial.ARMS)
    replay = decompose(rows, traces, plan)
    for arm, item in replay.items():
        if sum(item["components"].values()) != pairs[arm+"_vs_plain"]["verifier"]:
            raise ValueError("miss decomposition disagrees with loader")
    return dict(out, primary=trial.PRIMARY, live=live, paired=pairs, randomization=exact, replay=replay,
                scope="Live verifier misses include rejected inputs. Other engine misses include prefill. "
                      "Replay components are accounting contrasts conditional on the ordinary demands. "
                      "No drive traffic or timing inference. Positive changes indicate more misses.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=trial.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--partial", action="store_true")
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    report = summarize(*trial.physical.read(args.input), trial.read_plan(pilot=args.pilot),
                       pilot=args.pilot, partial=args.partial)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
