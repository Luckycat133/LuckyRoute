#!/usr/bin/env python3
"""Validate and summarize renewal serving runs comparing group and rolling arms."""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import (
    bench_renewal as study,
    summarize_counterbalanced as paired,
    summarize_numeric as numeric,
)
from scripts.summarize_partition_tasks import geometry, matches
from scripts.summarize_pin_serving import _manifest

SWAP_MB = 1024
BOOTSTRAP_SEED = 691324
BOOTSTRAP_DRAWS = 10000


def _check_run_horizons(run: dict, plan: dict) -> None:
    if "horizons" not in run:
        raise ValueError("missing run horizons")
    mode = run.get("mode")
    actual = run["horizons"]
    if mode == "group" and actual is None:
        return
    if (mode == "rolling" and isinstance(actual, list)
            and all(type(h) is int for h in actual) and actual == plan["horizons"]):
        return
    raise ValueError(f"{mode} horizons mismatch")


def _check_raw_prompts(run: dict, cap: int) -> None:
    prompts = run.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("missing prompts in run")
    for name, row in prompts.items():
        score = row.get("score")
        if not isinstance(score, dict):
            raise ValueError(f"missing score for prompt {name}")
        digest = score.get("visible_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid visible_sha256 for prompt {name}")
        truncated = score.get("truncated")
        if not isinstance(truncated, bool):
            raise ValueError(f"invalid truncated flag for prompt {name}")
        if truncated and row.get("completion_tokens") != cap:
            raise ValueError(f"truncated row cap mismatch for prompt {name}")
        if "moe_misses" not in row or type(row["moe_misses"]) is not int:
            raise ValueError(f"missing or invalid moe_misses for prompt {name}")
        geometry(row, False)


def validate(data, plan, *, partial=False, pilot=False):
    manifest = data["manifest"]
    _manifest(manifest, plan, pilot, experiment=study)
    todo = study.partition.counter.validate_progress(data, plan, manifest)
    runs = data["runs"]
    if not runs or (todo and not partial):
        raise ValueError("incomplete renewal serving study")
    cap = plan.get("max_tokens", numeric.CAP)
    for run in runs:
        mode = run.get("mode")
        if mode not in study.ARMS:
            raise ValueError(f"unknown arm mode: {mode}")
        _check_run_horizons(run, plan)
        _check_raw_prompts(run, cap)
    blocks = paired._rows(
        data,
        plan,
        arms_per_block=2,
        expected_cap=cap,
        expected_dataset="GSM8K main train",
    )
    return blocks


def _randomization_two_arm(orders: list[list[str]], group_slot_outcomes: list[dict[int, tuple[int, int]]]) -> dict:
    """Exact two-sided randomization over all 924 balanced two-arm orders.

    Preserves within-group slot outcomes using exact Fraction correct/minute
    computed from integer milliseconds.
    """
    n_groups = len(orders)
    if n_groups != 12 or len(group_slot_outcomes) != n_groups:
        raise ValueError("expected 12 groups for two-arm exact randomization")
    for seq in orders:
        if set(seq) != {"group", "rolling"} or len(seq) != 2:
            raise ValueError("invalid two-arm order")
    n_first = sum(1 for seq in orders if seq[0] == "rolling")
    if n_first != n_groups // 2:
        raise ValueError("orders must be balanced across slots")

    def rate_diff_from_assignment(rolling_first_mask: int) -> Fraction:
        r_hits = r_ms = g_hits = g_ms = 0
        for i, seq in enumerate(orders):
            outcomes = group_slot_outcomes[i]
            rolling_first = bool((rolling_first_mask >> i) & 1)
            if rolling_first:
                rh, rms = outcomes[0]
                gh, gms = outcomes[1]
            else:
                gh, gms = outcomes[0]
                rh, rms = outcomes[1]
            r_hits += rh
            r_ms += rms
            g_hits += gh
            g_ms += gms
        return Fraction(60000) * (Fraction(r_hits, r_ms) - Fraction(g_hits, g_ms))

    observed_mask = 0
    for i, seq in enumerate(orders):
        if seq[0] == "rolling":
            observed_mask |= (1 << i)
    observed_frac = rate_diff_from_assignment(observed_mask)

    orbit: list[Fraction] = []
    for combo in combinations(range(n_groups), n_groups // 2):
        mask = 0
        for idx in combo:
            mask |= (1 << idx)
        orbit.append(rate_diff_from_assignment(mask))

    extreme = sum(1 for val in orbit if abs(val) >= abs(observed_frac))
    return dict(
        assignments=len(orbit),
        as_or_more_extreme=extreme,
        p_two_sided=extreme / len(orbit),
        observed=float(observed_frac),
    )


def _bootstrap_groups(group_stats: list[dict[str, dict]], seed: int = BOOTSTRAP_SEED, draws: int = BOOTSTRAP_DRAWS) -> dict:
    rng = np.random.default_rng(seed)
    n = len(group_stats)
    idx = rng.integers(n, size=(draws, n))

    def arr(arm: str, key: str) -> np.ndarray:
        return np.array([g[arm][key] for g in group_stats], dtype=np.float64)

    g_hits, r_hits = arr("group", "correct"), arr("rolling", "correct")
    g_ms, r_ms = arr("group", "total_ms"), arr("rolling", "total_ms")
    g_n, r_n = arr("group", "questions"), arr("rolling", "questions")
    g_miss, r_miss = arr("group", "engine_misses"), arr("rolling", "engine_misses")

    g_h_s = g_hits[idx].sum(axis=1)
    r_h_s = r_hits[idx].sum(axis=1)
    g_ms_s = g_ms[idx].sum(axis=1)
    r_ms_s = r_ms[idx].sum(axis=1)
    g_n_s = g_n[idx].sum(axis=1)
    r_n_s = r_n[idx].sum(axis=1)
    g_m_s = g_miss[idx].sum(axis=1)
    r_m_s = r_miss[idx].sum(axis=1)

    rate_diff = 60000.0 * (r_h_s / r_ms_s - g_h_s / g_ms_s)
    acc_pp = 100.0 * ((r_h_s / r_n_s) - (g_h_s / g_n_s))
    wall_ratio = r_ms_s / g_ms_s
    misses_ratio = r_m_s / g_m_s

    def ci(x: np.ndarray) -> list[float]:
        return np.percentile(x, [2.5, 97.5]).tolist()

    return dict(
        seed=seed,
        draws=draws,
        unit="paired_group",
        rate_difference_95_ci=ci(rate_diff),
        accuracy_pp_95_ci=ci(acc_pp),
        wall_ratio_95_ci=ci(wall_ratio),
        misses_ratio_95_ci=ci(misses_ratio),
    )


def summarize(data, plan, *, partial=False, pilot=False):
    blocks = validate(data, plan, partial=partial, pilot=pilot)
    runs = data["runs"]
    if partial:
        return dict(
            pilot=pilot,
            complete=bool(data.get("complete", False)),
            validated_runs=len(runs),
        )

    raw_by_arm_order: dict[str, dict[str, dict]] = {"group": {}, "rolling": {}}
    norm_by_arm_order: dict[str, list[dict]] = {"group": [], "rolling": []}
    run_swaps: dict[int, float] = {}
    run_warmups: list[dict] = []

    for blk_idx, (block_plan, grp_norm) in enumerate(zip(plan["blocks"], blocks)):
        ordered_keys = [str(it["index"]) for it in block_plan["items"]]
        for arm in study.ARMS:
            norm_prompts = grp_norm[arm]
            for k in ordered_keys:
                norm_by_arm_order[arm].append(norm_prompts[k])

    for run in runs:
        arm = run["mode"]
        blk = run["block"]
        if "swap_delta_mb" not in run:
            raise ValueError(f"missing swap_delta_mb in run for block {blk} arm {arm}")
        if "warmup_counts" not in run:
            raise ValueError(f"missing warmup_counts in run for block {blk} arm {arm}")
        swap_mb = float(run["swap_delta_mb"])
        run_swaps[blk] = max(run_swaps.get(blk, swap_mb), swap_mb)
        run_warmups.append(dict(block=blk, mode=arm, warmup_counts=run["warmup_counts"]))
        for k, row in run["prompts"].items():
            raw_by_arm_order[arm][k] = row

    arms_metrics = {arm: paired._half_metrics(norm_by_arm_order[arm]) for arm in study.ARMS}

    # Descriptive raw geometry, misses, ttft, and matches
    geometry_desc = {}
    misses_desc = {}
    ttft_desc = {}
    for arm in study.ARMS:
        rows = [run["prompts"][str(it["index"])] for run in runs if run["mode"] == arm for it in plan["blocks"][run["block"]]["items"]]
        geos = [geometry(r, False) for r in rows]
        geometry_desc[arm] = {
            k: sum(g[k] for g in geos) for k in geos[0]
        } if geos else {}
        engine_misses = sum(int(r["moe_misses"]) for r in rows)
        misses_desc[arm] = dict(
            engine_misses=engine_misses,
        )
        ttft_vals = [float(r["ttft_ms"]) for r in rows]
        ttft_desc[arm] = dict(
            count=len(ttft_vals),
            sum_ms=sum(ttft_vals),
            mean_ms=(sum(ttft_vals) / len(ttft_vals)) if ttft_vals else None,
            p95_ms=float(np.percentile(ttft_vals, 95)) if ttft_vals else None,
        )

    common_keys = [k for k in raw_by_arm_order["group"] if k in raw_by_arm_order["rolling"]]
    match_totals = {}
    if common_keys:
        flags = [matches(raw_by_arm_order["group"][k], raw_by_arm_order["rolling"][k]) for k in common_keys]
        match_totals = {k: sum(int(bool(f[k])) for f in flags) for k in flags[0]}

    group_stats = []
    group_slot_outcomes = []
    orders = [list(b["order"]) for b in plan["blocks"]]
    slot_totals: dict[str, dict[int, dict[str, int]]] = {
        arm: {0: dict(count=0, correct=0, total_ms=0, engine_misses=0), 1: dict(count=0, correct=0, total_ms=0, engine_misses=0)}
        for arm in study.ARMS
    }
    band_totals: dict[str, dict[str, dict[str, int]]] = {
        arm: {
            "1-2": dict(count=0, correct=0, total_ms=0, engine_misses=0),
            "3-12": dict(count=0, correct=0, total_ms=0, engine_misses=0),
        }
        for arm in study.ARMS
    }
    for blk_idx, (block_plan, grp_norm) in enumerate(zip(plan["blocks"], blocks)):
        ordered_keys = [str(it["index"]) for it in block_plan["items"]]
        per_arm = {}
        slot_map = {}
        for slot, arm in enumerate(block_plan["order"]):
            rows = [grp_norm[arm][k] for k in ordered_keys]
            hits = sum(int(bool(r["correct"])) for r in rows)
            ms = sum(round(r["total_s"] * 1000) for r in rows)
            e_miss = sum(int(run["prompts"][k]["moe_misses"]) for run in runs if run["block"] == blk_idx and run["mode"] == arm for k in ordered_keys)
            per_arm[arm] = dict(questions=len(rows), correct=hits, total_ms=ms, engine_misses=e_miss)
            slot_map[slot] = (hits, ms)
            st = slot_totals[arm][slot]
            st["count"] += len(rows)
            st["correct"] += hits
            st["total_ms"] += ms
            st["engine_misses"] += e_miss
            for j, k in enumerate(ordered_keys):
                band = "1-2" if j < 2 else "3-12"
                bt = band_totals[arm][band]
                r = grp_norm[arm][k]
                bt["count"] += 1
                bt["correct"] += int(bool(r["correct"]))
                bt["total_ms"] += round(r["total_s"] * 1000)
                bt["engine_misses"] += int(raw_by_arm_order[arm][k]["moe_misses"])
        group_stats.append(per_arm)
        group_slot_outcomes.append(slot_map)

    rand_result = None if pilot else _randomization_two_arm(orders, group_slot_outcomes)
    if rand_result is not None:
        obs_cpm_diff = float(arms_metrics["rolling"]["correct_per_minute"] - arms_metrics["group"]["correct_per_minute"])
        if abs(rand_result["observed"] - obs_cpm_diff) > 1e-6:
            raise ValueError("randomization observed differs from arms correct_per_minute difference")
    boot_result = None if pilot else _bootstrap_groups(group_stats)

    omitted = [idx + 1 for idx in range(len(plan["blocks"])) if run_swaps.get(idx, 0.0) >= SWAP_MB]
    kept = [idx + 1 for idx in range(len(plan["blocks"])) if idx + 1 not in omitted]
    if kept:
        kept_g_hits = sum(group_stats[g - 1]["group"]["correct"] for g in kept)
        kept_g_ms = sum(group_stats[g - 1]["group"]["total_ms"] for g in kept)
        kept_r_hits = sum(group_stats[g - 1]["rolling"]["correct"] for g in kept)
        kept_r_ms = sum(group_stats[g - 1]["rolling"]["total_ms"] for g in kept)
        kept_g_rate = 60000.0 * kept_g_hits / kept_g_ms
        kept_r_rate = 60000.0 * kept_r_hits / kept_r_ms
        kept_diff = kept_r_rate - kept_g_rate
    else:
        kept_g_rate = None
        kept_r_rate = None
        kept_diff = None
    swap_sensitivity = dict(
        threshold_mb=SWAP_MB,
        omitted_group_ids=omitted,
        kept_group_ids=kept,
        kept_group_rate=kept_g_rate,
        kept_rolling_rate=kept_r_rate,
        kept_rate_difference=kept_diff,
    )

    plan_sha256 = study.FROZEN

    return dict(
        pilot=pilot,
        complete=bool(data.get("complete", False)),
        validated_runs=len(runs),
        planned_primary=plan.get("primary"),
        plan_sha256=plan_sha256,
        arms=arms_metrics,
        randomization=rand_result,
        bootstrap=boot_result,
        swap_sensitivity=swap_sensitivity,
        group_stats=group_stats,
        orders=orders,
        slot_totals=slot_totals,
        band_totals=band_totals,
        geometry=geometry_desc,
        misses=misses_desc,
        ttft=ttft_desc,
        matches=match_totals,
        warmups=run_warmups,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    plan = study.read_plan(pilot=args.pilot)
    data = json.loads(args.input.read_text())
    report = summarize(data, plan, partial=args.partial, pilot=args.pilot)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
