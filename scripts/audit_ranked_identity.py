#!/usr/bin/env python3
"""Post-hoc CPU-only identity audit for ranked_serving.json (not primary or prespecified)."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_ranked_serving as study
from scripts.summarize_partition_tasks import matches
from scripts.summarize_ranked_serving import validate

CATEGORIES = (
    "same_route_digest",
    "differing_partition",
    "different_digest_same_partition",
)
POSITIONS = ("first", "second", "later")


def _position_bucket(position_1based: int) -> str:
    if position_1based == 1:
        return "first"
    if position_1based == 2:
        return "second"
    return "later"


def first_change(hex_a: str, hex_b: str) -> int | None:
    raw_a = bytes.fromhex(hex_a)
    raw_b = bytes.fromhex(hex_b)
    limit = min(len(raw_a), len(raw_b))
    for i in range(limit):
        if raw_a[i] != raw_b[i]:
            return i + 1
    if len(raw_a) != len(raw_b):
        return limit + 1
    return None


def _wall_ms(row: dict) -> int:
    return round(row["total_s"] * 1000)


def _verify_route_digest_invariant(key: str, arm_a: str, arm_b: str, row_a: dict, row_b: dict) -> None:
    if row_a["route_sha256"] != row_b["route_sha256"]:
        return
    if row_a["partition"] != row_b["partition"] or row_a["verifier_lookups"] != row_b["verifier_lookups"]:
        raise ValueError(
            f"route_sha256 invariant violated for {arm_a} vs {arm_b} at item {key}"
        )


def _empty_bucket_stats() -> dict:
    return {
        "count": 0,
        "same_raw_proposals": 0,
        "equal_text_matches": 0,
        "verifier_misses_delta_sum": 0,
        "engine_misses_delta_sum": 0,
        "wall_ms_delta_sum": 0,
    }


def audit_data(data: dict, plan: dict, *, pilot: bool = False) -> dict:
    validate(data, plan, pilot=pilot, partial=False)

    rows_by_arm: dict[str, dict[str, dict]] = {arm: {} for arm in study.ARMS}
    for run in data["runs"]:
        rows_by_arm[run["mode"]].update(run["prompts"])

    ordered_items: list[tuple[str, int, int]] = []
    for group_idx, block in enumerate(plan["blocks"], start=1):
        for pos_idx, item in enumerate(block["items"], start=1):
            ordered_items.append((str(item["index"]), group_idx, pos_idx))

    pairs: dict[str, dict] = {}
    for arm_a, arm_b in combinations(study.ARMS, 2):
        pair_name = f"{arm_b}_vs_{arm_a}"
        cat_stats = {cat: _empty_bucket_stats() for cat in CATEGORIES}
        pos_stats = {pos: {cat: 0 for cat in CATEGORIES} for pos in POSITIONS}
        differing_items: list[dict] = []

        for key, group_idx, pos_idx in ordered_items:
            row_a = rows_by_arm[arm_a][key]
            row_b = rows_by_arm[arm_b][key]
            _verify_route_digest_invariant(key, arm_a, arm_b, row_a, row_b)

            same_route = row_a["route_sha256"] == row_b["route_sha256"]
            same_part = row_a["partition"] == row_b["partition"]
            if same_route:
                cat = "same_route_digest"
            elif not same_part:
                cat = "differing_partition"
            else:
                cat = "different_digest_same_partition"

            pos_bucket = _position_bucket(pos_idx)
            pos_stats[pos_bucket][cat] += 1

            prop_eq = row_a["proposal_log"] == row_b["proposal_log"]
            text_eq = bool(matches(row_a, row_b)["match"])

            v_delta = row_b["verifier_misses"] - row_a["verifier_misses"]
            e_delta = row_b["moe_misses"] - row_a["moe_misses"]
            w_delta = _wall_ms(row_b) - _wall_ms(row_a)

            bucket = cat_stats[cat]
            bucket["count"] += 1
            if prop_eq:
                bucket["same_raw_proposals"] += 1
            if text_eq:
                bucket["equal_text_matches"] += 1
            bucket["verifier_misses_delta_sum"] += v_delta
            bucket["engine_misses_delta_sum"] += e_delta
            bucket["wall_ms_delta_sum"] += w_delta

            if cat != "same_route_digest":
                differing_items.append({
                    "group": group_idx,
                    "position": pos_idx,
                    "position_bucket": pos_bucket,
                    "item_key": key,
                    "category": cat,
                    "proposal_stream_equal": prop_eq,
                    "proposal_first_change": first_change(row_a["proposal_log"], row_b["proposal_log"]),
                    "partition_first_change": first_change(row_a["partition"], row_b["partition"]),
                    "mtp_cycles_delta": row_b["mtp_cycles"] - row_a["mtp_cycles"],
                    "differing_verification_calls": {
                        "verifier_lookups_delta": row_b["verifier_lookups"] - row_a["verifier_lookups"],
                        "verifier_misses_delta": v_delta,
                        "victims_delta": row_b["victims"] - row_a["victims"],
                    },
                })

        pairs[pair_name] = {
            "total_items": len(ordered_items),
            "categories": cat_stats,
            "by_planned_position": pos_stats,
            "differing_items": differing_items,
        }

    return {
        "audit_type": "post_hoc_diagnostic",
        "prespecified": False,
        "causal_subsetting": False,
        "p_values_computed": False,
        "new_hypotheses": False,
        "route_digest_invariant_verified": True,
        "pairs": pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=study.OUTPUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    plan = study.read_plan(pilot=args.pilot)
    data = json.loads(args.input.read_text())
    report = audit_data(data, plan, pilot=args.pilot)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_text(args.out, payload)


if __name__ == "__main__":
    main()
