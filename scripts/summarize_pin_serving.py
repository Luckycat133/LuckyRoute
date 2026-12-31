#!/usr/bin/env python3
"""Audit recorded verifier slots, then replay offline lower bounds separately."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import physical_trace as trace
from luckyroute._safety import atomic_write_text
from scripts import bench_pin_serving as study, summarize_numeric as numeric
from scripts.summarize_partition_tasks import geometry, matches

BUDGETS = (0, 1, 4, 8, 16, 32, study.LIMIT)
PLAIN, GUARD, SHORT = study.ARMS


def randomization(orders, differences, *, arms=study.ARMS):
    """Hold third-arm slots fixed. Compare second minus first with balanced orders."""
    left, right, fixed = arms
    if (len(differences) != study.BLOCKS or any(type(d) is not int for d in differences)
            or len(set(arms)) != 3 or Counter(map(tuple, orders)) != Counter(list(permutations(arms))*2)):
        raise ValueError("expected one integer contrast per assigned order")
    strata = [[i for i, o in enumerate(orders) if o[slot] == fixed] for slot in range(3)]
    # Convert to later minus earlier, then assign
    # the right policy to the later slot in exactly two of each stratum's blocks.
    gaps = [d if o.index(left) < o.index(right) else -d for o, d in zip(orders, differences)]
    orbit = [2*sum(gaps[i] for pair in choices for i in pair)-sum(gaps)
             for choices in product(*(combinations(s, 2) for s in strata))]
    observed = sum(differences)
    extreme = sum(abs(x) >= abs(observed) for x in orbit)
    return dict(observed=observed, differences=differences, assignments=len(orbit),
                as_or_more_extreme=extreme, p_two_sided=extreme/len(orbit),
                omit_group_range=[observed-max(differences), observed-min(differences)])


def _manifest(actual, plan, pilot, experiment=study):
    expected, payload = experiment.controls(plan, pilot)
    ref = json.loads(study.partition.OUTPUT.read_bytes())["manifest"]
    expected.update({k: ref[k] for k in ("hardware", "versions")})
    for k in ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
              "tokenizer.json", "config.json", "model.safetensors.index.json"):
        h = ref["sha256"][k]
        if not re.fullmatch(r"[0-9a-f]{64}", h):
            raise ValueError("missing reference model or server fingerprint")
        expected["sha256"][k] = h
    if actual != expected:
        raise ValueError("changed plan, controls or runtime fingerprint")
    return study.config(payload)


def emitted(calls, length):
    """Hash only the retained rows associated with the streamed sequence.

    The anchor is already counted by the engine. An explicit stop or cap may
    cut off tokens queued from the final verifier call. Do not compare those
    trailing inputs to earlier positions in the other schedule.
    """
    digest = hashlib.sha256()
    for width, kept, events in calls:
        rows = np.asarray([x.ids for x in events], dtype="<u2").reshape(len(events), width, -1)
        take = min(kept, length)
        digest.update(rows[:, :take].transpose(1, 0, 2).tobytes())
        length -= take
    if length:
        raise ValueError("missing retained rows")
    return digest.hexdigest()


def _request(raw, row, config, arm, budgets, inspect):
    if (not isinstance(raw, bytes) or study.numeric.digest(raw) != row.get("trace_sha256")
            or not re.fullmatch(r"[0-9a-f]{64}", row["score"].get("visible_sha256", ""))
            or (row["score"]["truncated"] and row["completion_tokens"] != study.numeric.CAP)):
        raise ValueError("missing or invalid trace, digest or termination")
    (_, calls), = trace.requests(raw, [row["mtp_cycles"]], caps=config["caps"], k=config["k"],
                                 experts=config["hot"].shape[1])
    result = trace.audit(calls, **config, protect=arm in (GUARD, SHORT), budgets=budgets)
    if inspect is not None:
        result["inspection"] = inspect(arm, calls, config)
    geo = geometry(dict(row, partition=result["partition"]), arm == SHORT)
    result["emitted"] = emitted(calls, row["mtp_tokens"]-1)
    counts = {name: sum(values) for name, values in result["counts"].items()}
    if (counts["misses"] > row["moe_misses"]
            or counts["lookups"]-counts["misses"] > row["moe_hits"]):
        raise ValueError("verifier counts exceed engine totals")
    stats = dict(questions=1, correct=int(row["score"]["correct"]), truncated=int(row["score"]["truncated"]),
                 tokens=row["completion_tokens"], engine_misses=row["moe_misses"],
                 engine_lookups=row["moe_misses"]+row["moe_hits"], **geo, **counts)
    return dict(result, stats=stats, raw=row)


def validate(data, traces, plan, *, partial=False, pilot=False, newest=False, budgets=(),
             experiment=study, inspect=None):
    """Check all counters. Only a live writer can request a tail-only audit."""
    config = _manifest(data["manifest"], plan, pilot, experiment)
    todo = study.partition.counter.validate_progress(data, plan, data["manifest"])
    if not data["runs"] or (todo and not partial) or (newest and not partial):
        raise ValueError("incomplete study")
    names = {study.member(r["block"], r["mode"], name) for r in data["runs"] for name in r["prompts"]}
    if set(traces) != names:
        raise ValueError("missing or extra binary traces")
    results = {a: {} for a in experiment.ARMS}
    lengths = {}
    for i, block in enumerate(plan["blocks"]):
        group = data["runs"][3*i:3*i+3]
        if not group:
            break
        items = block["items"]
        ids = [x["index"] for x in items]
        order = block["order"][:len(group)]
        manifest = dict(data["manifest"], items=items, phase=i, order=order)
        numeric._check_half(dict(manifest=manifest, runs=group, complete=True), i, ids, expected_order=order)
        for run in group:
            arm = run["mode"]
            for key, row in run["prompts"].items():
                if lengths.setdefault(key, row["prompt_tokens"]) != row["prompt_tokens"]:
                    raise ValueError("different input lengths")
                if not newest or run is data["runs"][-1]:
                    raw = traces[study.member(i, arm, key)]
                    results[arm][key] = _request(raw, row, config, arm, budgets, inspect)
    return results


def _sum(rows, field):
    return {k: sum(x[field][k] for x in rows.values()) for k in next(iter(rows.values()))[field]}


def _by_layer(rows, field):
    return {k: np.sum([x[field][k] for x in rows.values()], axis=0).tolist()
            for k in next(iter(rows.values()))[field]}


def compare(left, right):
    """All assigned questions, including caps and response changes."""
    rows = []
    for key, a in left.items():
        b = right[key]
        flags = matches(a["raw"], b["raw"])
        flags.update({field: a[field] == b[field] for field in
                      ("partition", "initial", "selected", "retained", "emitted")})
        flags["same_calls_and_ids"] = flags["partition"] and flags["selected"]
        delta = b["stats"]["misses"]-a["stats"]["misses"]
        flags.update(fewer=delta < 0, more=delta > 0, tied=delta == 0)
        rows.append(flags)
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def by_position(rows, plan, *, pair=(PLAIN, GUARD)):
    """Compare actual verifier occupancy after prefill, by question order.

    Even the first measured question follows warm-up and prefill. Later
    questions can additionally differ due to the preceding measured work.
    """
    groups = [b["items"] for b in plan["blocks"]]
    if not groups or any(len(g) != len(groups[0]) for g in groups):
        raise ValueError("expected equal group sizes")
    result = []
    for j, items in enumerate(zip(*groups)):
        keys = [str(x["index"]) for x in items]
        comparisons = [{k: rows[arm][k] for k in keys} for arm in pair]
        diff = sum(comparisons[1][k]["stats"]["misses"]-comparisons[0][k]["stats"]["misses"] for k in keys)
        result.append(dict(position=j+1, questions=len(keys), change=diff, **compare(*comparisons)))
    return result


def summarize(data, traces, plan, *, partial=False, pilot=False):
    rows = validate(data, traces, plan, partial=partial, pilot=pilot, budgets=() if partial else BUDGETS)
    out = dict(frozen=study.FROZEN, pilot=pilot, complete=data["complete"], arms=len(data["runs"]))
    if partial:
        return out
    live = {a: _sum(values, "stats") for a, values in rows.items()}
    layers = {a: _by_layer(values, "counts") for a, values in rows.items()}
    if not live[PLAIN]["wide"] or not live[GUARD]["wide"] or live[SHORT]["wide"]:
        raise ValueError("draft schedule manipulation not exercised")
    by_layer = {a: _by_layer(values, "minimum") for a, values in rows.items()}
    offline = {a: {k: sum(v) for k, v in curve.items()} for a, curve in by_layer.items()}
    block_deltas = [sum(rows[GUARD][str(x["index"])]["stats"]["misses"]
                        - rows[PLAIN][str(x["index"])]["stats"]["misses"] for x in b["items"])
                    for b in plan["blocks"]]
    test = None if pilot else randomization([b["order"] for b in plan["blocks"]], block_deltas)
    actual = live[GUARD]["misses"]-live[PLAIN]["misses"]
    pinned = live[GUARD]["pin_misses"]-live[PLAIN]["pin_misses"]
    base, target = offline[PLAIN]["0"], offline[GUARD][str(study.LIMIT)]
    penalty = target-offline[GUARD]["0"]
    shift = offline[GUARD]["0"]-base
    gap = (live[GUARD]["misses"]-target)-(live[PLAIN]["misses"]-base)
    positions = by_position(rows, plan)
    if (sum(block_deltas) != actual or penalty+shift+gap != actual
            or sum(p["change"] for p in positions) != actual):
        raise ValueError("inconsistent miss decomposition")
    return dict(out, primary=study.PRIMARY, randomization=test, live=live, live_by_layer=layers,
                position_diagnostics=positions,
                paired=dict(guard_vs_plain=compare(rows[PLAIN], rows[GUARD]),
                            short_vs_guard=compare(rows[GUARD], rows[SHORT])),
                verifier_delta=dict(total=actual, pinned=pinned, unpinned=actual-pinned,
                                    hot=(live[GUARD]["misses"]-live[GUARD]["cold_misses"])
                                        -(live[PLAIN]["misses"]-live[PLAIN]["cold_misses"])),
                simulated=dict(minimum=offline, minimum_by_layer=by_layer,
                               reconciliation=dict(initial_or_demand_shift=shift, pin_constraint=penalty,
                                                   change_in_gap_to_own_minimum=gap)),
                scope="Measured distinct layer-call misses include rejected inputs. Engine totals include "
                      "other work. No timing or drive traffic inference. Simulated minima hold each request's "
                      "first observed occupancy, IDs and calls fixed. One slot per expert, no prefetch. "
                      "Changing the physical budget in replay does not change the router. "
                      "The exact test assumes sharp no effect on either assigned position or subsequent runs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report = summarize(*study.read(args.input), study.read_plan(pilot=args.pilot),
                       partial=args.partial, pilot=args.pilot)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")

