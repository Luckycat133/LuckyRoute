#!/usr/bin/env python3
"""Summarize ranked serving runs comparing forecast, plain, and roster arms."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_ranked_serving as study, summarize_counterbalanced as paired
from scripts.summarize_partition_tasks import geometry, matches
from scripts.summarize_pin_serving import _manifest, randomization as pin_randomization

HEX64 = re.compile(r"[0-9a-f]{64}")
SWAP_MB = 1024


def _check_row(row, cap):
    score = row.get("score") or {}
    if not HEX64.fullmatch(score.get("visible_sha256", "")):
        raise ValueError("invalid visible digest")
    if score.get("truncated") and row.get("completion_tokens") != cap:
        raise ValueError("invalid truncation length")
    if not HEX64.fullmatch(row.get("route_sha256", "")):
        raise ValueError("invalid route_sha256")
    for field in ("verifier_lookups", "verifier_misses", "victims"):
        val = row.get(field)
        if type(val) is not int or val < 0:
            raise ValueError(f"invalid {field}")
    geo = geometry(row, False)
    calls, verified = geo["calls"], geo["verified"]
    lookups, misses, victims = row["verifier_lookups"], row["verifier_misses"], row["victims"]
    moe_misses, moe_hits = row["moe_misses"], row["moe_hits"]
    if not (240 * calls <= lookups <= 240 * verified):
        raise ValueError("verifier_lookups out of cycle bounds")
    if not (victims <= misses <= lookups):
        raise ValueError("verifier_misses or victims out of bounds")
    if misses > moe_misses or (lookups - misses) > moe_hits:
        raise ValueError("verifier counts exceed engine totals")
    return geo


def validate(data, plan, *, pilot=False, partial=False):
    _manifest(data["manifest"], plan, pilot, experiment=study)
    todo = study.physical.partition.counter.validate_progress(data, plan, data["manifest"])
    if not data.get("runs") or (todo and not partial):
        raise ValueError("incomplete ranked serving study")
    blocks = paired._rows(data, plan)
    cap = study.numeric.CAP
    cycles = {arm: [] for arm in study.ARMS}
    for run in data["runs"]:
        arm = run["mode"]
        for row in run["prompts"].values():
            cycles[arm].append(_check_row(row, cap))
    totals = {a: {k: sum(x[k] for x in vals) for k in vals[0]}
              for a, vals in cycles.items() if vals}
    return blocks, totals


def summarize(data, plan, *, partial=False, pilot=False):
    blocks, geo_totals = validate(data, plan, pilot=pilot, partial=partial)
    progress = dict(pilot=pilot, complete=bool(data.get("complete")),
                    validated_runs=len(data["runs"]))
    if partial:
        return progress
    rows_by_arm = {arm: {} for arm in study.ARMS}
    run_swaps = {}
    for run in data["runs"]:
        arm = run["mode"]
        rows_by_arm[arm].update(run["prompts"])
        blk = run["block"]
        run_swaps[blk] = max(run_swaps.get(blk, 0.0), run["swap_delta_mb"])
    arms = study.ARMS
    miss_diag = {}
    total_victims = 0
    for arm in arms:
        rows = list(rows_by_arm[arm].values())
        v_miss = sum(r["verifier_misses"] for r in rows)
        v_look = sum(r["verifier_lookups"] for r in rows)
        e_miss = sum(r["moe_misses"] for r in rows)
        victims = sum(r["victims"] for r in rows)
        total_victims += victims
        miss_diag[arm] = dict(verifier_misses=v_miss, verifier_lookups=v_look,
                              outside_verifier_misses=e_miss - v_miss,
                              engine_misses=e_miss, victims=victims)
    matched = {}
    for a, b in combinations(arms, 2):
        flags = [matches(rows_by_arm[a][k], rows_by_arm[b][k]) for k in rows_by_arm[a]]
        route_eq = sum(rows_by_arm[a][k]["route_sha256"] == rows_by_arm[b][k]["route_sha256"]
                       for k in rows_by_arm[a])
        matched[f"{b}_vs_{a}"] = dict(
            digest={k: sum(f[k] for f in flags) for k in flags[0]}, route_sha256=route_eq)
    if pilot:
        return dict(geometry=geo_totals, counts=progress, miss_diagnostics=miss_diag,
                    matched=matched, total_victims=total_victims,
                    validated_runs=progress["validated_runs"])
    comp = paired.comparison(plan, blocks, study.FROZEN, "paired group of 18 questions", arms=arms)
    comp["secondary_rate_randomization"] = comp.pop("conditional_randomization")
    orders = [b["order"] for b in plan["blocks"]]
    group_deltas, omitted_groups, kept_ms = [], [], []
    for idx, (block, grp) in enumerate(zip(plan["blocks"], blocks)):
        ms_map = {a: sum(round(grp[a][str(it["index"])]["total_s"] * 1000) for it in block["items"])
                  for a in arms}
        group_deltas.append(ms_map["forecast"] - ms_map["plain"])
        if run_swaps.get(idx, 0.0) >= SWAP_MB:
            omitted_groups.append(idx + 1)
        else:
            kept_ms.append((ms_map["forecast"], ms_map["plain"]))
    cond_rand = pin_randomization(orders, group_deltas, arms=("plain", "forecast", "roster"))
    expected_diff_ms = round(1000 * (comp["arms"]["forecast"]["total_s"] - comp["arms"]["plain"]["total_s"]))
    if cond_rand["observed"] != expected_diff_ms:
        raise ValueError("conditional_randomization observed mismatch")
    ttft = {}
    for arm in arms:
        slot_vals = [[] for _ in range(3)]
        for block in plan["blocks"]:
            slot = block["order"].index(arm)
            for item in block["items"]:
                slot_vals[slot].append(rows_by_arm[arm][str(item["index"])]["ttft_ms"])
        by_slot = [dict(slot=s + 1, sum_ms=sum(v), count=len(v),
                        mean_ms=(sum(v) / len(v)) if v else None)
                   for s, v in enumerate(slot_vals)]
        all_v = [x for v in slot_vals for x in v]
        ttft[arm] = dict(sum_ms=sum(all_v), count=len(all_v),
                         mean_ms=(sum(all_v) / len(all_v)) if all_v else None, by_slot=by_slot)
    filtered_ratio = (sum(f for f, _ in kept_ms) / sum(p for _, p in kept_ms)) if kept_ms else None
    return dict(comp, conditional_randomization=cond_rand, geometry=geo_totals,
                miss_diagnostics=miss_diag, matched=matched, total_victims=total_victims,
                ttft=ttft, omitted_group_ids=omitted_groups,
                filtered_forecast_to_plain_ms_ratio=filtered_ratio,
                timing_note="total_s stores exact integer milliseconds divided by 1000.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report = summarize(json.loads(args.input.read_text()), study.read_plan(pilot=args.pilot),
                       partial=args.partial, pilot=args.pilot)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")

