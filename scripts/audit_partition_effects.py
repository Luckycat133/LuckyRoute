#!/usr/bin/env python3
"""Isolate call boundaries on matching committed verifier trajectories."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.partition_effects import boundary_table, pair_extrema, partition_totals
from scripts import audit_epochs as audit

METRICS = ("changed_layer_rows", "replaced_ids", "omitted_native", "retained_cold")
SCHEDULES = ("usual", "short")


def read(directory, mode):
    schedules, masks = {}, {}

    def collect(name, calls, hot):
        lengths = [step.kept for step in calls]
        offsets = np.concatenate([np.arange(d) for d in lengths])
        reset = np.concatenate([step.reset[:step.kept] for step in calls])
        schedules[name] = len(lengths), offsets, reset
        masks[name] = hot

    _, retained, hashes, versions = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=collect)
    return dict(schedules=schedules, masks=masks, retained=retained, hashes=hashes, versions=versions)


def _at(cost, age):
    return cost[np.arange(len(age)), age].sum(0).tolist()


def _difference(a, b):
    changed = (a != b).any(-1)
    replaced = ~(a[..., None] == b[..., None, :]).any(-1)
    return [int(changed.sum()), int(replaced.sum())]


def evaluate(native, first, recorded, hot, schedules):
    n, layers, _ = native.shape
    table = boundary_table(native, first, hot, audit.W)
    events = (table.native_count[1:, 1] > table.native_count[1:, 0]).sum(1)
    informative = int((events > 0).sum())
    carry = np.arange(n) % audit.W
    costs = table.costs(carry)
    u, v = schedules
    diff = abs(u[0]-v[0])
    unequal = (u[1][1:] == 0) != (v[1][1:] == 0)
    lower = int(np.sort(events)[:diff].sum())
    local = int(events[unequal].sum())
    pair = _at(table.costs(u[1]), v[1])[:2]
    if pair != _difference(u[2], v[2]) or not lower <= local <= pair[0]:
        raise AssertionError("boundary-only pair differs from direct recovery")
    best, worst = pair_extrema(table, (u[0], audit.W), (v[0], 2))
    if not lower <= best <= pair[0] <= worst:
        raise AssertionError("invalid pair bounds")
    result = dict(best=best, worst=worst, rows=n, layer_rows=n*layers, gaps=n-1, informative=informative,
                  different_cuts=int(unequal.sum()), count_lower=lower, cut_lower=local,
                  changed_rows=pair[0], replaced_ids=pair[1],
                  changed_inputs=int((u[2] != v[2]).any((1, 2)).sum()))
    out = {}
    for name, (count, age, reset), width in zip(SCHEDULES, schedules, (audit.W, 2)):
        obs = _at(costs, age)
        ends = np.append(np.flatnonzero(age[1:] == 0)+1, n)
        hits = sum(audit._cold(reset[i:j], hot) for i, j in zip(np.r_[0, ends[:-1]], ends))
        if (len(ends) != count or age.max() >= width or obs != _difference(reset, recorded)
                + [audit._extra(reset, native), hits]):
            raise AssertionError("observed reset differs from direct replay")
        dist = partition_totals(costs[:, :width], count)
        if not all(a <= x <= b for a, x, b in zip(dist["minimum"], obs, dist["maximum"])):
            raise AssertionError("recorded boundaries lie outside the attainable range")
        out[name] = dict(observed=obs, groups=count, width=width, **dist)
    return dict(pair=result, schedules=out)


def summarize(prompts):
    data = list(prompts.values())
    pairs = {k: sum(d["pair"][k] for d in data) for k in data[0]["pair"]}
    totals = {}
    for name in SCHEDULES:
        parts = [d["schedules"][name] for d in data]
        report = {k: np.sum([p[k] for p in parts], 0).tolist() for k in ("observed", "minimum", "maximum")}
        report["mean"] = [float(sum(Fraction(p["total"][j], p["paths"]) for p in parts))
                          for j in range(len(METRICS))]
        report["groups"] = sum(p["groups"] for p in parts)
        report["possible_exact_matches"] = sum(p["identical"] > 0 for p in parts)
        totals[name] = report
    return dict(pairs=pairs, schedules=totals, prompts=prompts)


def run(directory=audit.live.DEFAULT_DIR):
    a, b = (read(directory, mode) for mode in ("epoch", "epoch_short"))
    if (a["hashes"] != b["hashes"] or a["versions"] != b["versions"]
            or a["retained"].keys() != b["retained"].keys()):
        raise ValueError("different server or inputs")
    details = {}
    for name, (hashes, retained, output) in a["retained"].items():
        other_hashes, other_lists, other_output = b["retained"][name]
        if (hashes != other_hashes or not np.array_equal(retained, other_lists) or output != other_output
                or not np.array_equal(a["masks"][name], b["masks"][name])):
            raise ValueError("need matching ordered retained streams, lists and masks")
        details[name] = evaluate(*retained, a["masks"][name], (a["schedules"][name], b["schedules"][name]))
    return dict(evidence="CPU only. Repartition retained lists from the two matching Carry runs. "
                         "No rejected work, feedback, cache transitions or timing. Counts per prompt fixed.",
                metrics=list(METRICS), **summarize(details))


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

