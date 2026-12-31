#!/usr/bin/env python3
"""Account for cross-invocation reuse at fixed capacity, including discarded work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import block_cache, epoch_cache
from luckyroute.placement_transfer import rank_mask
from luckyroute._safety import atomic_write_text
from scripts import audit_epochs as audit


def peak_interval(delta):
    """Largest positive excess on a contiguous interval, in serving order."""
    prefix = np.cumsum(delta, dtype=np.int64)
    return int((prefix-np.minimum.accumulate(np.minimum(prefix, 0))).max(initial=0))


def interval_report(result, rule, limit):
    delta = result["real"]-result["shadow"]
    owed = result["owed"]
    changes = np.diff(owed, axis=0, prepend=np.zeros_like(owed[:1]))
    if (np.any(changes+delta > 0) or np.any(np.cumsum(delta) > 0)
            or np.any(result["topup"] > np.minimum(result["real"], result["shadow"]))):
        raise AssertionError("invalid layer-level accounting")
    live = np.cumsum(changes)
    peak = peak_interval(delta)
    if np.any(live < 0) or peak > live.max() or (limit is not None and live.max() > limit):
        raise AssertionError("inconsistent interval bound")
    key = f"{rule}_{limit if limit is not None else 'free'}"
    return {f"{key}_total": int(result["real"].sum()),
            f"{key}_topup": int(result["topup"].sum()),
            f"{key}_more": int((delta.sum(1) > 0).sum()),
            f"peak_{key}_debt": int(live.max()),
            f"peak_{key}_interval": peak,
            f"peak_{key}_call": int(delta.sum(1).max(initial=0))}


def evaluate(calls, hot, initial=None):
    if initial is None:
        initial = hot
    first = [step.first for step in calls]
    group = [step.carry for step in calls]
    kept = [step.kept for step in calls]
    proposal, pins, epoch = epoch_cache.calls(first, group, hot, kept, audit.W)
    on_call = np.zeros_like(proposal)
    layers = np.arange(len(hot))[:, None]
    for block, step in enumerate(calls):
        on_call[block, layers, step.reset] = True
    if not np.array_equal(on_call & ~hot, proposal & ~hot):
        raise ValueError("different first-pass and invocation-local cold IDs")
    report = dict(calls=len(calls), positions=sum(map(len, first)), kept=sum(kept),
                  peak_pinned=int(pins.sum(-1).max()),
                  peak_required=int((proposal | pins).sum(-1).max()),
                  requests_first=int((proposal & ~hot).sum()),
                  requests_epoch=int((epoch & ~hot).sum()),
                  extra=int((epoch & ~proposal).sum()))
    if report["requests_epoch"]-report["requests_first"] != report["extra"]:
        raise ValueError("unexpected warm additions")
    baseline_first = block_cache.replay(proposal, initial)
    for label, baseline in (("first", baseline_first), ("call", block_cache.replay(on_call, initial)),
                            ("epoch", block_cache.replay(epoch, initial))):
        for rule, values in baseline.items():
            report[f"{rule}_{label}"] = int(values.sum())
    for rule in ("lru", "lfu"):
        result = epoch_cache.replay(initial, proposal, pins, epoch, rule=rule)
        if result["extra_hits"].sum() != report["extra"]:
            raise AssertionError("unprotected reused weight")
        report[f"{rule}_protected"] = int(result["shadow"].sum())
        report[f"{rule}_coupled"] = int(result["real"].sum())
        delta = result["real"].sum(1)-result["shadow"].sum(1)
        report[f"{rule}_more_on_call"] = int((delta > 0).sum())
        report[f"peak_{rule}_additional_loads"] = int(delta.max(initial=0))
        report[f"peak_{rule}_owed"] = int(result["owed"].max())
        report.update(interval_report(result, rule, None))
        # Pinning can change the comparator. Price that change separately.
        report[f"peak_{rule}_pin_interval"] = peak_interval(result["shadow"]-baseline_first[rule])
        for limit in (1, 4, 16):
            limited = epoch_cache.replay(initial, proposal, pins, epoch, rule=rule, debt_limit=limit)
            if not np.array_equal(limited["shadow"], result["shadow"]):
                raise AssertionError("repayment changed the reference")
            report.update(interval_report(limited, rule, limit))
    return report


def aggregate(prompts):
    if not prompts:
        raise ValueError("no prompts")
    return {k: (max if k.startswith("peak_") else sum)(r[k] for r in prompts.values())
            for k in next(iter(prompts.values()))}


def study(directory, mode):
    prompts, capacities, pressure = {}, [], {}
    slots = (2*audit.W-1)*audit.cap.K
    training, _, _ = audit.live.numeric.serving_pilot()
    smaller = rank_mask(training, [slots]*len(training))

    def compare(name, calls, hot):
        if np.any(smaller & ~hot):
            raise AssertionError("smaller cache did not start from a subset of the roster")
        capacities.append(hot.sum(1).tolist())
        prompts[name] = evaluate(calls, hot)
        pressure[name] = evaluate(calls, hot, smaller)

    recorded, _, _, _ = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=compare)
    if (not capacities or any(c != capacities[0] for c in capacities)
            or set(recorded["prompts"]) != set(prompts)):
        raise ValueError("missing or misaligned prompts")
    totals = aggregate(prompts)
    for a, b in (("calls", "calls"), ("positions", "verified"), ("kept", "kept"),
                 ("requests_first", "cold_per_call_first"), ("requests_epoch", "cold_per_call_epoch")):
        if totals[a] != recorded["totals"][b]:
            raise AssertionError("inconsistent recorded demand")
    return dict(capacities=capacities[0], totals=totals, prompts=prompts,
                smaller=dict(slots_per_layer=slots, totals=aggregate(pressure), prompts=pressure))


def run(directory=audit.live.DEFAULT_DIR):
    data = {mode: study(directory, mode) for mode in audit.live.MODES}
    caps = data["call"]["capacities"]
    if any(r["capacities"] != caps for r in data.values()):
        raise ValueError("different slot counts")
    return dict(evidence="CPU cache simulation on verifier shortlists. No prefill, SSD or timing data.",
                prompt_start="reset to top training counts at physical capacity", decay=.96, epoch=audit.W,
                minimum_slots=min(caps), total_slots=sum(caps), traces=data)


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
