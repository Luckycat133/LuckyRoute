#!/usr/bin/env python3
"""Audit the paired longer-cap rerun and follow the same questions across budgets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_budget as study, summarize_counterbalanced as paired
from scripts.summarize_numeric import _half_metrics, _interval, digest

FROZEN = "86b92c5b5b17af9c1f4271222da8774f42aff901012033942362ab2f384477f6"
BASE, REUSE = study.ARMS


def read_plan(path=study.PLAN):
    raw = path.read_bytes()
    source = paired.read_plan(study.base.PLAN)
    if digest(raw) != FROZEN or json.loads(raw) != study.make_plan(source):
        raise ValueError("changed plan, generator or original data")
    return json.loads(raw)


def _outcome(row):
    if row["truncated"]:
        return "cut"
    if row["correct"]:
        return "correct"
    return "missing" if row["missing"] else "wrong"


def _joint(x, y):
    return f"{_outcome(x)}_{_outcome(y)}"


def _comparison(groups):
    b, c = ([list(group[a].values()) for group in groups] for a in study.ARMS)
    indices = np.random.default_rng(study.SEED).integers(len(groups), size=(study.DRAWS, len(groups)))

    def totals(rows):
        counts = [[sum(r["correct"] for r in group), sum(round(1e3*r["total_s"]) for r in group),
                   len(group)] for group in rows]
        return np.asarray(counts, dtype=np.int64)[indices].sum(axis=1).T

    hb, tb, n = totals(b)
    hc, tc, _ = totals(c)
    bins = Counter(_joint(x, y) for u, v in zip(b, c) for x, y in zip(u, v))
    metrics = {arm: _half_metrics([r for group in groups for r in group[arm].values()])
               for arm in study.ARMS}
    left, right = metrics[BASE], metrics[REUSE]
    size = sum(bins.values())
    return dict(n=size, arms=metrics, uniform_then_reuse=bins,
                gains=sum(v for k, v in bins.items() if k.endswith("_correct") and k != "correct_correct"),
                losses=sum(v for k, v in bins.items() if k.startswith("correct_") and k != "correct_correct"),
                correct_per_minute_delta=right["correct_per_minute"]-left["correct_per_minute"],
                correct_per_minute_ci=_interval(60000*(hc/tc - hb/tb)),
                accuracy_pp=100*(right["correct"]-left["correct"])/size,
                accuracy_pp_ci=_interval(100*(hc-hb)/n),
                wall_ratio=right["total_s"]/left["total_s"], wall_ratio_ci=_interval(tc/tb))


def _transition(original, repeat):
    pairs = Counter()
    past = {a: Counter() for a in study.ARMS}
    for old, new in zip(original, repeat):
        for key in old[BASE]:
            pairs[_joint(old[BASE][key], old[REUSE][key]) + "_to_" +
                  _joint(new[BASE][key], new[REUSE][key])] += 1
            for a in study.ARMS:
                past[a][_outcome(old[a][key])+"_to_"+_outcome(new[a][key])] += 1
    return dict(per_policy=past, paired=pairs)


def _stream_checks(data, original):
    before = {(r["block"], r["mode"]): r["prompts"] for r in original["runs"]}
    stats = {a: Counter() for a in study.ARMS}
    for run in data["runs"]:
        arm = run["mode"]
        earlier = before[run["block"], arm]
        counts = stats[arm]
        for key, row in run["prompts"].items():
            ref = earlier[key]
            if row["prompt_tokens"] != ref["prompt_tokens"]:
                raise ValueError("different prompt token count across budgets")
            if row["score"]["truncated"] and row["completion_tokens"] != study.CAP:
                raise ValueError("truncated below the new cap")
            if ref["score"]["truncated"]:
                continue
            counts["original_stops"] += 1
            if row["score"]["truncated"]:
                continue
            counts["stopped_twice"] += 1
            counts["identical_digest"] += int(row["text_sha16"] == ref["text_sha16"])
            counts["identical_prediction"] += int(row["score"]["prediction"] == ref["score"]["prediction"])
    return stats


def summarize(data, halves, *, partial=False):
    plan = read_plan()
    original = json.loads(study.base.OUTPUT.read_bytes())
    earlier = paired.summarize(original, halves)
    groups = paired._rows(original, paired.read_plan(study.base.PLAN))
    paired._check_inputs(data, study.PLAN, plan, halves, controls=study.controls)
    if not data["runs"] or (not data["complete"] and not partial):
        raise ValueError("incomplete budget sensitivity study")
    repeat = paired._rows(data, plan, arms_per_block=len(study.ARMS), expected_cap=study.CAP)
    stats = _stream_checks(data, original)
    if not data["complete"]:
        return dict(complete=False, validated_runs=len(data["runs"]))
    baseline = _comparison(groups)
    ref = earlier["paired_comparisons"][f"{REUSE}_vs_{BASE}"]
    if abs(baseline["correct_per_minute_delta"] - ref["correct_per_minute_diff"]) > 1e-10:
        raise ValueError("different reference contrast")
    return dict(complete=True, plan_sha256=FROZEN, original_cap=plan["original_max_tokens"],
                repeat_cap=study.CAP, bootstrap=plan["bootstrap"], original=baseline,
                repeat=_comparison(repeat), transitions=_transition(groups, repeat),
                fingerprints=stats, note="Exploratory extension on all original prompts. Paired group "
                "percentile intervals describe each run separately. Each generation starts from scratch. "
                "Different budgets were evaluated at different times. No causal cross-budget claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=study.OUTPUT.parent)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.partial and args.out:
        parser.error("partial checks cannot overwrite a published result")
    halves = [json.loads((args.directory / f"numeric_half_{i}.json").read_bytes()) for i in range(2)]
    value = summarize(json.loads((args.directory/study.OUTPUT.name).read_bytes()), halves, partial=args.partial)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
