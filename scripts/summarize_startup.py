#!/usr/bin/env python3
"""Summarize startup-switching serving runs comparing forecast, plain, and startup arms."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_startup as study, summarize_counterbalanced as paired
from scripts.summarize_partition_tasks import matches
from scripts.summarize_pin_serving import _manifest, randomization as pin_randomization
from scripts.summarize_ranked_serving import _check_row

SWAP_MB = 1024


def _expected_active_rules(mode: str, n_prompts: int) -> str:
    total_len = n_prompts + 1  # inclusive of warmup at index 0
    if mode == "forecast":
        return "F" * total_len
    if mode == "plain":
        return "P" * total_len
    if mode == "startup":
        # Forecast through warmup (0) and first two scored questions (1, 2), then Plain.
        prefix = "FFF"
        if total_len <= len(prefix):
            return prefix[:total_len]
        return prefix + "P" * (total_len - len(prefix))
    raise ValueError(f"unknown arm mode: {mode}")


def _check_active_rules(run: dict) -> str:
    mode = run["mode"]
    prompts = run["prompts"]
    if mode not in study.ARMS:
        raise ValueError(f"invalid run mode: {mode}")
    active = run["active_rules"]
    if not isinstance(active, str) or not active:
        raise ValueError("missing or invalid active_rules")
    if set(active) - {"F", "P"}:
        raise ValueError("unexpected characters in active_rules")
    expected_len = len(prompts) + 1
    if len(active) != expected_len:
        raise ValueError("active_rules length mismatch inclusive of warmup")
    expected = _expected_active_rules(mode, len(prompts))
    if active != expected:
        raise ValueError(f"active_rules mismatch for mode {mode}: got {active}, expected {expected}")
    return active


def _holm_adjust(raw_pvals: dict[str, float]) -> dict[str, dict]:
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    running_max = 0.0
    adjusted = {}
    for rank, (name, p) in enumerate(items):
        factor = m - rank
        adj = min(1.0, p * factor)
        running_max = max(running_max, adj)
        adjusted[name] = {
            "raw_p_two_sided": p,
            "holm_p_two_sided": running_max,
            "rank": rank + 1,
            "multiplier": factor,
            "p": running_max,
        }
    return adjusted


def validate(data, plan, *, pilot=False, partial=False):
    """Validate manifest, progress, rows, and per-run active_rules; supports arm-level partial."""
    manifest = data["manifest"]
    _manifest(manifest, plan, pilot, experiment=study)
    todo = study.ranked.physical.partition.counter.validate_progress(data, plan, manifest)
    runs = data["runs"]
    if not runs or (todo and not partial):
        raise ValueError("incomplete startup serving study")
    observed_rules = []
    for run in runs:
        active = _check_active_rules(run)
        observed_rules.append({
            "block": run["block"],
            "mode": run["mode"],
            "active_rules": active,
            "n_prompts": len(run["prompts"]),
        })
    blocks = paired._rows(data, plan, expected_dataset="GSM8K main train")
    cap = study.numeric.CAP
    cycles = {arm: [] for arm in study.ARMS}
    for run in runs:
        arm = run["mode"]
        for row in run["prompts"].values():
            cycles[arm].append(_check_row(row, cap))
    totals = {
        a: {k: sum(x[k] for x in vals) for k in vals[0]}
        for a, vals in cycles.items()
        if vals
    }
    return blocks, totals, observed_rules


def _split_summary(blocks: list[dict], plan: dict) -> dict:
    """Summarize split 1-2 vs 3-18 from raw per-block, per-arm prompt maps."""
    segments = {
        "1-2": (0, 2),
        "3-18": (2, None),
    }
    out = {seg: {arm: {"count": 0, "total_ms": 0, "ttft_ms_sum": 0.0,
                        "verifier_misses": 0, "outside_verifier_misses": 0,
                        "engine_misses": 0, "correct": 0, "truncated": 0}
                 for arm in study.ARMS}
           for seg in segments}
    for blk_idx, (block, grp) in enumerate(zip(plan["blocks"], blocks)):
        ordered_keys = [str(it["index"]) for it in block["items"]]
        for arm in study.ARMS:
            if arm not in grp:
                continue
            prompts = grp[arm]
            for seg_name, (start, end) in segments.items():
                seg_keys = ordered_keys[start:end]
                bucket = out[seg_name][arm]
                for k in seg_keys:
                    row = prompts[k]
                    v_miss = row["verifier_misses"]
                    e_miss = row["moe_misses"]
                    score = row["score"]
                    bucket["count"] += 1
                    bucket["total_ms"] += round(row["total_s"] * 1000)
                    bucket["ttft_ms_sum"] += row["ttft_ms"]
                    bucket["verifier_misses"] += v_miss
                    bucket["outside_verifier_misses"] += e_miss - v_miss
                    bucket["engine_misses"] += e_miss
                    bucket["correct"] += int(bool(score["correct"]))
                    bucket["truncated"] += int(bool(score["truncated"]))
    for seg_name, arm_map in out.items():
        for arm, bucket in arm_map.items():
            cnt = bucket["count"]
            bucket["ttft_mean_ms"] = (bucket["ttft_ms_sum"] / cnt) if cnt else None
    return out


def summarize(data, plan, *, partial=False, pilot=False):
    blocks, geo_totals, observed_rules = validate(data, plan, pilot=pilot, partial=partial)
    runs = data["runs"]
    progress = dict(
        pilot=pilot,
        complete=bool(data["complete"]),
        validated_runs=len(runs),
        observed_active_rules=observed_rules,
    )
    if partial:
        return progress
    rows_by_arm = {arm: {} for arm in study.ARMS}
    run_swaps = {}
    for run in runs:
        arm = run["mode"]
        rows_by_arm[arm].update(run["prompts"])
        blk = run["block"]
        swap_mb = run["swap_delta_mb"]
        if blk in run_swaps:
            run_swaps[blk] = max(run_swaps[blk], swap_mb)
        else:
            run_swaps[blk] = swap_mb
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
        miss_diag[arm] = dict(
            verifier_misses=v_miss,
            verifier_lookups=v_look,
            outside_verifier_misses=e_miss - v_miss,
            engine_misses=e_miss,
            victims=victims,
        )
    matched = {}
    for a, b in combinations(arms, 2):
        flags = [matches(rows_by_arm[a][k], rows_by_arm[b][k]) for k in rows_by_arm[a]]
        route_eq = sum(
            rows_by_arm[a][k]["route_sha256"] == rows_by_arm[b][k]["route_sha256"]
            for k in rows_by_arm[a]
        )
        matched[f"{b}_vs_{a}"] = dict(
            digest={k: sum(f[k] for f in flags) for k in flags[0]},
            route_sha256=route_eq,
        )
    raw_blocks = [{} for _ in plan["blocks"]]
    for run in runs:
        raw_blocks[run["block"]][run["mode"]] = run["prompts"]
    split_summary = _split_summary(raw_blocks, plan)
    if pilot:
        return dict(
            geometry=geo_totals,
            counts=progress,
            miss_diagnostics=miss_diag,
            matched=matched,
            split_1_2_vs_3_18=split_summary,
            total_victims=total_victims,
            validated_runs=progress["validated_runs"],
        )
    comp = paired.comparison(
        plan, blocks, study.FROZEN, "paired group of 18", arms=arms
    )
    comp.pop("conditional_randomization", None)
    comp["statistical_note"] = (
        "Two conditional randomization tests hold the remaining arm fixed per contrast "
        "under the sharp null with possible cache carryover, using two-sided Holm correction; "
        "all other contrasts and paired block bootstrap intervals are descriptive."
    )
    orders = [b["order"] for b in plan["blocks"]]
    deltas_vs_plain = []
    deltas_vs_forecast = []
    omitted_groups = []
    kept_groups = []
    kept_totals_ms = {a: 0 for a in arms}
    for idx, (block, grp) in enumerate(zip(plan["blocks"], blocks)):
        ms_map = {
            a: sum(round(grp[a][str(it["index"])]["total_s"] * 1000) for it in block["items"])
            for a in arms
        }
        deltas_vs_plain.append(ms_map["startup"] - ms_map["plain"])
        deltas_vs_forecast.append(ms_map["startup"] - ms_map["forecast"])
        if run_swaps[idx] >= SWAP_MB:
            omitted_groups.append(idx + 1)
        else:
            kept_groups.append(idx + 1)
            for a in arms:
                kept_totals_ms[a] += ms_map[a]
    primary_test = pin_randomization(
        orders, deltas_vs_plain, arms=("plain", "startup", "forecast")
    )
    secondary_test = pin_randomization(
        orders, deltas_vs_forecast, arms=("forecast", "startup", "plain")
    )
    expected_diff_plain = round(1000 * (comp["arms"]["startup"]["total_s"] - comp["arms"]["plain"]["total_s"]))
    if primary_test["observed"] != expected_diff_plain:
        raise ValueError("primary randomization observed mismatch")
    expected_diff_forecast = round(1000 * (comp["arms"]["startup"]["total_s"] - comp["arms"]["forecast"]["total_s"]))
    if secondary_test["observed"] != expected_diff_forecast:
        raise ValueError("secondary randomization observed mismatch")
    holm = _holm_adjust({
        "startup_minus_plain_ms": primary_test["p_two_sided"],
        "startup_minus_forecast_ms": secondary_test["p_two_sided"],
    })
    for arm in arms:
        main_total_ms = round(comp["arms"][arm]["total_s"] * 1000)
        split_total_ms = split_summary["1-2"][arm]["total_ms"] + split_summary["3-18"][arm]["total_ms"]
        if split_total_ms != main_total_ms:
            raise ValueError(f"split sum mismatch for arm {arm}: {split_total_ms} != {main_total_ms}")
    ttft = {}
    for arm in arms:
        slot_vals = [[] for _ in range(3)]
        for block in plan["blocks"]:
            slot = block["order"].index(arm)
            for item in block["items"]:
                slot_vals[slot].append(rows_by_arm[arm][str(item["index"])]["ttft_ms"])
        by_slot = [
            dict(
                slot=s + 1,
                sum_ms=sum(v),
                count=len(v),
                mean_ms=(sum(v) / len(v)) if v else None,
            )
            for s, v in enumerate(slot_vals)
        ]
        all_v = [x for v in slot_vals for x in v]
        ttft[arm] = dict(
            sum_ms=sum(all_v),
            count=len(all_v),
            mean_ms=(sum(all_v) / len(all_v)) if all_v else None,
            by_slot=by_slot,
        )
    if kept_groups:
        retained_sum_ms = dict(kept_totals_ms)
        retained_wall_ratio_startup_vs_plain = (
            kept_totals_ms["startup"] / kept_totals_ms["plain"]
        )
        retained_wall_ratio_startup_vs_forecast = (
            kept_totals_ms["startup"] / kept_totals_ms["forecast"]
        )
    else:
        retained_sum_ms = None
        retained_wall_ratio_startup_vs_plain = None
        retained_wall_ratio_startup_vs_forecast = None
    swap_sensitivity = dict(
        threshold_mb=SWAP_MB,
        omitted_group_ids=omitted_groups,
        kept_group_ids=kept_groups,
        retained_sum_ms=retained_sum_ms,
        retained_wall_ratio_startup_vs_plain=retained_wall_ratio_startup_vs_plain,
        retained_wall_ratio_startup_vs_forecast=retained_wall_ratio_startup_vs_forecast,
        all_groups_startup_minus_plain_ms=sum(deltas_vs_plain),
        all_groups_startup_minus_forecast_ms=sum(deltas_vs_forecast),
        leave_one_group_out_startup_minus_plain_ms=primary_test["omit_group_range"],
        leave_one_group_out_startup_minus_forecast_ms=secondary_test["omit_group_range"],
    )
    return dict(
        comp,
        progress=progress,
        primary_randomization_startup_minus_plain=primary_test,
        secondary_randomization_startup_minus_forecast=secondary_test,
        holm_adjusted=holm,
        p=holm,
        geometry=geo_totals,
        miss_diagnostics=miss_diag,
        matched=matched,
        split_1_2_vs_3_18=split_summary,
        ttft=ttft,
        total_victims=total_victims,
        swap_sensitivity=swap_sensitivity,
        observed_active_rules=observed_rules,
        timing_note="total_s stores exact integer milliseconds divided by 1000.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report = summarize(
        json.loads(args.input.read_text()),
        study.read_plan(pilot=args.pilot),
        partial=args.partial,
        pilot=args.pilot,
    )
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
