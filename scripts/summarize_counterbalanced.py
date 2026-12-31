#!/usr/bin/env python3
"""Check the frozen design, recompute scores and compare paired request rates."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_counterbalanced as study
from scripts import bench_numeric as numeric
from scripts.summarize_numeric import _check_half, _half_metrics, _interval, _pair

ARMS = study.ARMS
ORIGINAL, BASE, REUSE = ARMS
FROZEN = "229cb7ddae9c30f3d62e6a804fb8987e61f199744f2a4776693f5f16cfc661fd"
SEED, DRAWS = 739375, 10000


def randomization(orders, totals, *, sizes=None, arms=ARMS):
    """Exact reference under no B/C effect on either slot or any later slot.

    The two measurements in each block stay at their observed times. Reassign
    labels within blocks, keeping all original-policy slots and the order
    multiplicities fixed. Every statistic uses all 12 pairs. Times are integer ms.
    """
    fixed, base, candidate = arms
    if (len(set(arms)) != 3 or len(orders) != study.BLOCKS or len(totals) != len(orders)
            or Counter(map(tuple, orders)) != Counter(list(permutations(arms)) * 2)):
        raise ValueError("expected each permutation twice")
    if sizes is None:
        sizes = [study.SIZE]*len(orders)
    if len(sizes) != len(orders) or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("expected an item count for each group")
    for block, size in zip(totals, sizes):
        if set(block) != set(arms):
            raise ValueError("missing or unknown arm")
        for hits, ms in block.values():
            if type(ms) is not int or ms <= 0 or type(hits) is not int or not 0 <= hits <= size:
                raise ValueError("invalid correct count or duration")
    groups = [[i for i, seq in enumerate(orders) if seq[slot] == fixed] for slot in range(3)]
    actual = {i for i, seq in enumerate(orders) if seq.index(base) < seq.index(candidate)}

    def difference(base_first):
        swap = actual ^ base_first
        hits = ms = 0
        for i, block in enumerate(totals):
            n, t = block[base if i in swap else candidate]
            hits += n
            ms += t
        return 60000 * (Fraction(hits, ms) - Fraction(total_hits - hits, total_ms - ms))

    values = [block[arm] for block in totals for arm in (base, candidate)]
    total_hits, total_ms = map(sum, zip(*values))
    observed = difference(actual)
    orbit = [difference(set().union(*choice))
             for choice in product(*(combinations(group, 2) for group in groups))]
    extreme = sum(abs(x) >= abs(observed) for x in orbit)
    return dict(assignments=len(orbit), as_or_more_extreme=extreme,
                p_two_sided=extreme / len(orbit), observed=float(observed))


def read_plan(path):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("study plan differs from the frozen design")
    plan = json.loads(raw)
    design = [(b["order"], [i["index"] for i in b["items"]]) for b in plan["blocks"]]
    if design != study.design() or plan["primary"] != study.PRIMARY:
        raise ValueError("design, item sample or primary outcome has changed")
    return plan


def _check_inputs(data, path, plan, halves, *, controls=study.controls):
    expected = controls(study.inputs(), path)
    actual = data["manifest"]
    for key, value in expected.items():
        if key == "sha256":
            if any(actual[key].get(k) != v for k, v in value.items()):
                raise ValueError("changed runtime or plan fingerprint")
        elif actual.get(key) != value:
            raise ValueError(f"unexpected study control {key}")
    used = set(numeric.serving_pilot()[2]["prompt_sha256"])
    if len(halves) != 2:
        raise ValueError("both reference halves required")
    for phase, half in enumerate(halves):
        # Reuse the validated primary study's version and external file identities.
        ids = numeric.indices()[phase*numeric.HALF:(phase+1)*numeric.HALF]
        _check_half(half, phase, ids)
        ref = half["manifest"]
        if any(ref[k] != actual[k] for k in ("profiles_sha256", "versions", "hardware")):
            raise ValueError("reference study has different runtime")
        external = {"config.json", "tokenizer.json", "model.safetensors.index.json",
                    "decode_moe.py", "moe_offload.py"}
        shared = numeric.runtime_manifest(study.inputs())["sha256"]
        if (set(ref["sha256"]) != set(shared) | external
                or any(not re.fullmatch("[0-9a-f]{64}", ref["sha256"][k]) for k in external)
                or any(actual["sha256"].get(k) != v for k, v in ref["sha256"].items())
                or set(actual["sha256"]) != set(expected["sha256"]) | external):
            raise ValueError("reference model or engine fingerprint mismatch")
        used.update(x["prompt_sha256"] for x in ref["items"])
    for block in plan["blocks"]:
        for item in block["items"]:
            h = item["prompt_sha256"]
            if h in used:
                raise ValueError("duplicate or overlapping prompt")
            used.add(h)
    study.validate_progress(data, plan, actual)


def _rows(data, plan, *, arms_per_block=3, expected_cap=numeric.CAP,
          expected_dataset: str = "GSM8K main test"):
    runs = data["runs"]
    blocks = []
    for i, block in enumerate(plan["blocks"]):
        if len(block["order"]) != arms_per_block:
            raise ValueError("unexpected number of policies per group")
        group = runs[arms_per_block*i:arms_per_block*(i+1)]
        if not group:
            break
        order = block["order"][:len(group)]
        manifest = dict(data["manifest"], items=block["items"], phase=i, order=order)
        ids = [item["index"] for item in block["items"]]
        raw = _check_half(dict(manifest=manifest, runs=group, complete=True), i, ids,
                          expected_order=order, expected_cap=expected_cap,
                          expected_dataset=expected_dataset)
        for item in ids:
            rows = [arm[str(item)] for arm in raw.values()]
            if len({x["prompt_tokens"] for x in rows}) != 1:
                raise ValueError("inconsistent prompt token counts")
            if any(abs(x["total_s"]*1000 - round(x["total_s"]*1000)) > 1e-6 for x in rows):
                raise ValueError("expected millisecond measurements")
        blocks.append(raw)
    return blocks


def summarize(data, halves, plan_path=study.PLAN, *, partial=False):
    plan = read_plan(plan_path)
    _check_inputs(data, plan_path, plan, halves)
    blocks = _rows(data, plan)
    if not data["complete"]:
        if not partial:
            raise ValueError("incomplete counterbalanced study")
        return dict(complete=False, validated_runs=len(data["runs"]))
    return comparison(plan, blocks, FROZEN, "paired block of 24 prompts")


def comparison(plan, blocks, plan_hash, unit, *, arms=ARMS):
    """Paired contrasts after validation of the task-specific scoring records."""
    fixed, control, treatment = arms
    contrast = "uniform and reuse" if arms == ARMS else f"{control} and {treatment}"
    orders = [b["order"] for b in plan["blocks"]]
    sizes = [len(b["items"]) for b in plan["blocks"]]
    if len(blocks) != len(orders) or any(
            set(group) != set(arms) or any(len(rows) != size for rows in group.values())
            for group, size in zip(blocks, sizes)):
        raise ValueError("unexpected group size or missing arm")
    by_arm = {}
    totals = [{} for _ in blocks]
    sampled = {}
    ok = {}
    draw = np.random.default_rng(SEED).integers(len(blocks), size=(DRAWS, len(blocks)))
    # Groups need not be equal in size. Recount the sampled tasks on each draw.
    sampled_tasks = np.asarray(sizes)[draw].sum(axis=1)
    for arm in arms:
        sets = [list(group[arm].values()) for group in blocks]
        ok[arm] = {k: r["correct"] for g in blocks for k, r in g[arm].items()}
        metrics = [_half_metrics(rows) for rows in sets]
        for i, (rows, m) in enumerate(zip(sets, metrics)):
            totals[i][arm] = (m["correct"], sum(round(r["total_s"]*1000) for r in rows))
        by_slot = [_half_metrics([r for order, rows in zip(orders, sets) if order[j] == arm
                                  for r in rows]) for j in range(3)]
        by_arm[arm] = dict(_half_metrics([row for rows in sets for row in rows]),
                           by_block=metrics, by_slot=by_slot)
        sampled[arm] = {k: np.array([m[k] for m in metrics])[draw].sum(axis=1)
                        for k in ("correct", "total_s", "total_output_tokens")}
    reference = randomization(orders, totals, sizes=sizes, arms=arms)
    comparisons = {}
    for base, cand in ((control, treatment), (fixed, control), (fixed, treatment)):
        b, c = by_arm[base], by_arm[cand]
        bs, cs = sampled[base], sampled[cand]
        wall = cs["total_s"] / bs["total_s"]
        rate = 60 * (cs["correct"]/cs["total_s"] - bs["correct"]/bs["total_s"])
        deltas = [q["correct_per_minute"] - p["correct_per_minute"]
                  for p, q in zip(b["by_block"], c["by_block"])]
        comparisons[f"{cand}_vs_{base}"] = {
            **_pair(ok, list(ok[base]), base, cand),
            "wall_s_ratio": c["total_s"] / b["total_s"],
            "aggregate_tok_per_s_ratio": c["aggregate_tok_per_s"] / b["aggregate_tok_per_s"],
            "correct_per_minute_diff": c["correct_per_minute"] - b["correct_per_minute"],
            "by_block_diff": deltas, "blocks_faster_correct": sum(d > 0 for d in deltas),
            "bootstrap_95_ci": {
                "correct_per_minute_diff_95_ci": _interval(rate),
                "wall_s_ratio_95_ci": _interval(wall),
                "aggregate_tok_per_s_ratio_95_ci": _interval(
                    (cs["total_output_tokens"] / bs["total_output_tokens"]) / wall),
                "accuracy_diff_pp_95_ci": _interval(100 * (cs["correct"] - bs["correct"]) / sampled_tasks),
            },
        }
    primary = comparisons[f"{treatment}_vs_{control}"]
    if abs(primary["correct_per_minute_diff"] - reference["observed"]) > 1e-9:
        raise ValueError("inconsistent primary statistic")
    return dict(complete=True, n_items=len(ok[fixed]), plan_sha256=plan_hash,
                primary=plan["primary"], conditional_randomization=reference,
                bootstrap=dict(seed=SEED, draws=DRAWS, unit=unit),
                arms=by_arm, paired_comparisons=comparisons,
                statistical_note="Conditional randomization assumes no direct or carryover effect of "
                f"interchanging {contrast} under the sharp null. All other contrasts and paired "
                "block bootstrap intervals are descriptive. Item-wise McNemar tests and conservative "
                "accuracy bounds assume independent items, which evolving caches can violate.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=study.OUTPUT.parent)
    cli.add_argument("--partial", action="store_true", help="Check progress without interim statistics")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.partial and args.out:
        cli.error("partial checks must not overwrite a published result")
    data = json.loads((args.directory / study.OUTPUT.name).read_text())
    halves = [json.loads((args.directory / f"numeric_half_{i}.json").read_text()) for i in range(2)]
    result = summarize(data, halves, partial=args.partial)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
