#!/usr/bin/env python3
"""Compare omission curves and separately simulate physical loads on two captures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import block_cache, epoch_cache, pin_curve, pin_reuse
from luckyroute._safety import atomic_write_text
from scripts import audit_epochs as audit
from scripts.replay_rolling import audit_summary

BUDGETS = (0, 6, 12, 24, 48, None)


def curves(native, first, hot, limits):
    # Pad after saturation so all layer curves share the same input scale.
    maximum = int(limits.max())
    rows = np.arange(maximum+1)
    output = {}
    for layer, mask in enumerate(hot):
        trace = [(x[~mask[x]].tolist(), b[~mask[b]].tolist())
                 for x, b in zip(native[:, layer], first[:, layer])]
        online = np.asarray(pin_curve.stack_curve(trace))
        opt = np.asarray(pin_curve.offline_curve(trace))
        if online[-1] != opt[-1] or np.any(online < opt) or np.any(np.diff(online) > 0):
            raise AssertionError("invalid omission curves")
        for label, curve in (("online", online), ("opt", opt)):
            counts = output.setdefault(label, dict(loss=np.zeros_like(rows), saturation=[],
                                                   unbounded=0, constant=0))
            counts["loss"] += curve[np.minimum(rows, min(limits[layer], len(curve)-1))]
            counts["unbounded"] += int(curve[-1])
            counts["saturation"].append(int(np.argmax(curve == curve[-1])))
            counts["constant"] += int(curve[0] == curve[-1])
    for counts in output.values():
        counts["loss"] = counts["loss"].tolist()
    return output


def replay(calls, hot, limits, budget):
    n = len(calls)
    cap = limits if budget is None else np.minimum(budget, limits)
    layer = np.arange(len(hot))[:, None]
    proposal, pins, demand = np.zeros((3, n, *hot.shape), bool)
    ranks = None
    retained = []
    missed = 0
    for t, step in enumerate(calls):
        if ranks is not None:
            pins[t] = ranks != 0
        proposal[t, layer, step.first] = True
        ids, ranks = pin_reuse.recover(step.native, step.first, hot, cap, step.kept, ranks)
        demand[t, layer, ids] = True
        kept = ids[:step.kept]
        retained.append(kept)
        missed += audit._extra(kept, step.native[:step.kept])
    if np.any(proposal & ~hot & ~demand) or np.any(demand & ~proposal & ~pins):
        raise AssertionError("recovery changed a mandatory cold purchase or used unpinned credit")
    extra = int((demand & ~proposal).sum())
    counts = dict(omitted=missed, cold_per_call=int((demand & ~hot).sum()), extra=extra,
                  peak_pins=int(pins.sum(-1).max()), total_pins=int(pins.sum()))
    for rule, values in block_cache.replay(demand, hot).items():
        counts[rule] = int(values.sum())
    for rule in ("lru", "lfu"):
        check = epoch_cache.replay(hot, proposal, pins, demand, rule=rule)
        if int(check["extra_hits"].sum()) != extra or check["real"].sum() < counts["offline"]:
            raise AssertionError("physical cache check failed")
        counts[rule+"_reference"] = int(check["shadow"].sum())
        counts[rule+"_coupled"] = int(check["real"].sum())
    digest = hashlib.sha256(np.concatenate(retained).astype("<u2").tobytes()).hexdigest()
    return dict(counts=counts, retained_sha256=digest)


def run(directory=audit.live.DEFAULT_DIR):
    schedules, paired, sources = {}, {}, {}
    limits = None
    for mode in ("epoch", "epoch_short"):
        prompts = {}

        def collect(name, calls, hot):
            nonlocal limits
            cap = hot.sum(1)-audit.W*calls[0].first.shape[-1]
            if limits is None:
                limits = cap
            if np.any(cap < 0) or not np.array_equal(limits, cap):
                raise ValueError("inconsistent or insufficient physical capacity")
            native, first = (np.concatenate([getattr(c, k)[:c.kept] for c in calls])
                             for k in ("native", "first"))
            if mode == "epoch":
                paired[name] = curves(native, first, hot, cap)
                sources[name] = native, first, hot
            elif not all(np.array_equal(p, q) for p, q in zip((native, first, hot), sources[name])):
                raise AssertionError("fixed lists must agree across captures")
            data = {}
            for budget in BUDGETS:
                label = "capacity" if budget is None else str(budget)
                item = replay(calls, hot, cap, budget)
                if item["counts"]["omitted"] != paired[name]["online"]["loss"][
                        -1 if budget is None else budget]:
                    raise AssertionError("retained credit replay disagrees with stack curve")
                if mode != "epoch" and item["retained_sha256"] != schedules["epoch"]["prompts"][
                        name][label]["retained_sha256"]:
                    raise AssertionError("partition dependence on retained inputs")
                data[label] = item
            prompts[name] = data

        recorded = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=collect)[0]
        if prompts.keys() != paired.keys():
            raise ValueError("mismatched prompts")
        totals = recorded["totals"]
        summary = {k: audit_summary([items[k]["counts"] for items in prompts.values()])
                   for k in next(iter(prompts.values()))}
        schedules[mode] = dict(calls=totals["calls"], retained=totals["kept"],
                               summary=summary, prompts=prompts)
    overall = {}
    for label in ("online", "opt"):
        combined = [item[label] for item in paired.values()]
        saturation = np.array([item["saturation"] for item in combined])
        overall[label] = dict(loss=np.sum([item["loss"] for item in combined], 0).tolist(),
                              unbounded=sum(item["unbounded"] for item in combined),
                              max_saturation=int(saturation.max()), over_limit=int((saturation > limits).sum()),
                              constant=sum(item["constant"] for item in combined))
    return dict(evidence="CPU replay of matching retained lists only for omission curves. "
                         "Cache simulations include rejected suffixes and use fixed acceptance counts.",
                limits=limits.tolist(), curves=overall, schedules=schedules, per_prompt=paired)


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

