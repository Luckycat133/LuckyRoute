#!/usr/bin/env python3
"""Rolling recovery on verifier shortlists, with mandatory weight admission.

Replay holds every gate input and retained length fixed. In particular it
does not estimate how a different model trajectory affects draft acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import block_cache, epoch_cache, rolling_reuse as rolling
from luckyroute._safety import atomic_write_text
from scripts import audit_epochs as audit


def horizon(residents):
    """Reserve enough slots for up to eight rows of new first-pass demand."""
    h = residents.sum(1)//audit.cap.K - audit.W
    if np.any(h < audit.W-1):
        raise ValueError("insufficient capacity to protect the rolling history")
    return h


def reroute(calls, hot, limits):
    """Reconstruct active pins at each entry and publish retained rows only."""
    prior = None
    route, pins = [], np.zeros((len(calls), *hot.shape), dtype=bool)
    maximum = int(max(limits))
    for i, step in enumerate(calls):
        if prior is not None:
            active = np.arange(len(prior), 0, -1)[:, None] <= limits
            pos, layer = np.where(active)
            pins[i, layer[:, None], prior[pos, layer]] = True
            pins[i] &= ~hot
        ids = rolling.recover(step.native, step.first, hot, limits, prior)
        route.append(ids)
        keep = ids[:step.kept]
        prior = keep if prior is None else np.concatenate((prior, keep))[-maximum:]
    return route, pins


def joined(calls, hot, limits):
    """Independent one-position last-selection oracle over retained rows."""
    last = np.full_like(hot, -int(max(limits))-1, dtype=np.int64)
    layers = np.arange(len(hot))[:, None]
    out = []
    for step in calls:
        for x, a in zip(step.native[:step.kept], step.first[:step.kept]):
            pair = x[:, :, None] == a[:, None, :]
            allowed = pair.any(-1) | (len(out)-last[layers, x] <= limits[:, None])
            valid = np.concatenate([allowed, ~pair.any(-2)], axis=1)
            ids = np.concatenate([x, a], axis=1)[valid & (np.cumsum(valid, axis=1) <= x.shape[1])]
            ids = ids.reshape(x.shape)
            last[layers, ids] = len(out)
            out.append(ids)
    return np.stack(out)


def measure(calls, hot):
    capacities = horizon(hot)
    first = [step.first for step in calls]
    carry = [step.carry for step in calls]
    kept = [step.kept for step in calls]
    proposed, pins, physical = epoch_cache.calls(first, carry, hot, kept, audit.W)
    layers = np.arange(len(hot))[:, None]
    result = {}
    previous = None
    for label, h in (("group", None), ("rolling", np.full_like(capacities, audit.W-1)),
                     ("capacity", capacities)):
        if h is None:
            route = carry
        else:
            route, pins = reroute(calls, hot, h)
            physical = np.zeros_like(proposed)
            for i, ids in enumerate(route):
                physical[i, layers, ids] = True
        retained = np.concatenate([ids[:r] for ids, r in zip(route, kept)])
        if h is not None and not np.array_equal(retained, joined(calls, hot, h)):
            raise AssertionError("decisions changed when the invocation boundaries moved")
        native = np.concatenate([step.native[:step.kept] for step in calls])
        recovered = (native[..., None] == retained[..., None, :]).any(-1)
        if previous is not None and np.any(previous & ~recovered):
            raise AssertionError("longer history lost a retained native expert")
        previous = recovered
        changed = sum(audit._changed(ids, ref) for ids, ref in zip(route, carry))
        missed = sum(audit._extra(ids, step.native) for ids, step in zip(route, calls))
        requests = int((physical & ~hot).sum())
        extra = int((physical & ~proposed).sum())
        if np.any((proposed & ~hot) & ~physical) or requests-extra != int((proposed & ~hot).sum()):
            raise AssertionError("different cold proposal accounting")
        stats = dict(retained_substitutes=int((~recovered).sum()), all_substitutes=missed,
                     changed_vs_group=changed, cold_per_call=requests, extra=extra,
                     peak_pins=int(pins.sum(-1).max()), peak_needed=int((pins | proposed).sum(-1).max()))
        for rule, values in block_cache.replay(physical, hot).items():
            stats[rule] = int(values.sum())
        for rule in ("lru", "lfu"):
            check = epoch_cache.replay(hot, proposed, pins, physical, rule=rule)
            if (int(check["extra_hits"].sum()) != extra or check["real"].sum() < stats["offline"]):
                raise AssertionError("invalid physical purchase accounting")
            stats[rule+"_reference"] = int(check["shadow"].sum())
            stats[rule+"_coupled"] = int(check["real"].sum())
        result[label] = dict(counts=stats, retained_sha256=hashlib.sha256(retained.astype("<u2").tobytes()).hexdigest())
    return result


def run(directory=audit.live.DEFAULT_DIR):
    modes = {}
    horizons = []
    for mode in audit.live.MODES:
        prompts = {}

        def collect(name, calls, hot):
            limits = horizon(hot).tolist()
            if not horizons:
                horizons.extend(limits)
            if horizons != limits:
                raise AssertionError("inconsistent capacity")
            prompts[name] = measure(calls, hot)

        recorded = audit.load(directory/f"epochs_{mode}.npz", mode, inspect_calls=collect)[0]
        observed = recorded["totals"]
        summary = dict(calls=observed["calls"], verified=observed["verified"], kept=observed["kept"])
        for label in ("group", "rolling", "capacity"):
            summary[label] = audit_summary([r[label]["counts"] for r in prompts.values()])
        if summary["group"]["cold_per_call"] != observed["cold_per_call_epoch"]:
            raise AssertionError("inconsistent group cold requests")
        modes[mode] = dict(summary=summary, prompts=prompts)
    # The two committed-group schedules were observed to have identical
    # retained shortlists. Check the new decisions directly as well.
    a, b = (modes[k]["prompts"] for k in ("epoch", "epoch_short"))
    if a.keys() != b.keys():
        raise AssertionError("mismatched prompts")
    matches = {label: sum(a[i][label]["retained_sha256"] == b[i][label]["retained_sha256"] for i in a)
               for label in ("group", "rolling", "capacity")}
    return dict(evidence="CPU replay on fixed verifier shortlists. No new generations or timings.",
                group=audit.W, rolling=audit.W-1, horizons=horizons, carry_schedule_matches=matches, traces=modes)


def audit_summary(rows):
    if not rows:
        raise ValueError("no measured prompts")
    return {key: (max if key.startswith("peak_") else sum)(r[key] for r in rows) for key in rows[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=audit.live.DEFAULT_DIR)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    payload = json.dumps(run(args.directory), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
