#!/usr/bin/env python3
"""Recount two-suite verdicts and paired regeneration matches without executing code."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_code_checks as study
from scripts import summarize_code as previous

base = study.base
FROZEN = "a5c0e6cf6a0bb04077cd835705b36b157ba0298b151b69aad1be0211cf45a069"


def read_plan(path, source):
    raw = path.read_bytes()
    if study.digest(raw) != FROZEN:
        raise ValueError("changed additional test plan")
    plan = json.loads(raw)
    if (plan["previous_sha256"] != study.digest(source.read_bytes())
            or plan["source_plan_sha256"] != previous.FROZEN
            or plan["generator_sha256"] != study.digest(Path(study.__file__).read_bytes())
            or plan["expanded_worker_sha256"] != study.digest(Path(study.extended_judge.__file__).read_bytes())
            or plan["primary"] != study.PRIMARY
            or [i["index"] for i in plan["items"] if i["test_sha256"] != i["checks_sha256"]]
            != [study.REPAIR]):
        raise ValueError("changed original results, grader or checks")
    return plan


def paired_row(old, new):
    """Count programs only when both rows actually supplied program bytes."""
    a, b = old["score"], new["score"]
    if old["prompt_tokens"] != new["prompt_tokens"]:
        raise ValueError("different prompt length during regeneration")
    same_visible = a["visible_sha256"] == b["visible_sha256"]
    ran_before = a["program_sha256"] is not None
    ran_now = b["program_sha256"] is not None
    same_program = ran_before and a["program_sha256"] == b["program_sha256"]
    if same_visible and ran_before and ran_now and not same_program:
        raise ValueError("same visible answer produced different program bytes")
    same_response = (same_visible and a["truncated"] == b["truncated"]
                     and old["text_sha16"] == new["text_sha16"]
                     and old["completion_tokens"] == new["completion_tokens"])
    original, expanded = b["outcome"], new["extended_outcome"]
    return dict(prior_outcome=a["outcome"], original=original, expanded=expanded,
                prior_program=ran_before, regenerated_program=ran_now,
                matched_response=same_response, matched_program=same_program,
                joint=original == expanded == "pass",
                rejected=original == "pass" and expanded != "pass")


def counts(rows):
    def histogram(key, subset=rows):
        return dict(Counter(r[key] for r in subset))

    matched = [r for r in rows if r["matched_program"]]
    rejected = [r for r in rows if r["rejected"]]
    return dict(
        tasks=len(rows), original=histogram("original"), expanded=histogram("expanded"),
        joint=sum(r["joint"] for r in rows), rejected=len(rejected),
        rejection_reasons=histogram("expanded", rejected),
        expanded_only=sum(r["expanded"] == "pass" and not r["joint"] for r in rows),
        matched_responses=sum(r["matched_response"] for r in rows),
        prior_programs=sum(r["prior_program"] for r in rows),
        regenerated_programs=sum(r["regenerated_program"] for r in rows),
        matched_programs=len(matched),
        changed_original_verdicts_on_matches=sum(r["prior_outcome"] != r["original"] for r in matched),
        matched_previous_passes=sum(r["prior_outcome"] == "pass" for r in matched),
        matched_previous_passes_rejected=sum(r["prior_outcome"] == "pass" and r["expanded"] != "pass"
                                             for r in matched))


def report(rows):
    names = set(rows[base.ARMS[0]])
    if any(set(group) != names for group in rows.values()):
        raise ValueError("missing paired task")
    arms = {k: counts(list(group.values())) for k, group in rows.items()}
    all_rows = [r for group in rows.values() for r in group.values()]
    a, b, c = base.ARMS
    pairs = {}
    for candidate, control in ((c, b), (b, a), (c, a)):
        x = {i for i in names if rows[candidate][i]["joint"]}
        y = {i for i in names if rows[control][i]["joint"]}
        pairs[f"{candidate}_vs_{control}"] = dict(gains=len(x-y), losses=len(y-x))
    rejected = {i for group in rows.values() for i, r in group.items() if r["rejected"]}
    return dict(arms=arms, total=counts(all_rows), distinct_tasks_with_rejections=len(rejected),
                joint_contrasts=pairs)


def summarize(data, source, halves, *, partial=False):
    protocol = previous.read_plan(base.PLAN)
    if source.get("complete") is not True or data["manifest"] != source["manifest"]:
        raise ValueError("incomplete baseline or different serving settings")
    meta = data.get("checks", {})
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(meta.get("numpy", ""))):
        raise ValueError("missing NumPy version")
    study.progress(data, protocol, source["manifest"], dict(plan_sha256=FROZEN, numpy=meta["numpy"]))
    for doc in (source, data):
        previous.paired._check_inputs(doc, base.PLAN, protocol, halves, controls=base.controls)
    rows = {k: {} for k in base.ARMS}
    lengths = {}
    for before, after in zip(source["runs"], data["runs"]):
        arm = before["mode"]
        previous._check_counters(before)
        previous._check_counters(after)
        for name, row in after["prompts"].items():
            if lengths.setdefault(name, row["prompt_tokens"]) != row["prompt_tokens"]:
                raise ValueError("inconsistent prompt length across arms")
            old = before["prompts"][name]
            previous._score(old, name, arm)
            rows[arm][int(name)] = paired_row(old, row)
    if not data["complete"]:
        if not partial:
            raise ValueError("incomplete paired grading run")
        return dict(complete=False, validated_runs=len(data["runs"]))
    reduced = {k: {i: r for i, r in group.items() if i != study.REPAIR} for k, group in rows.items()}
    return dict(complete=True, plan_sha256=FROZEN, primary=study.PRIMARY,
                all_tasks=report(rows), excluding_repair=report(reduced),
                repaired_item={k: group[study.REPAIR] for k, group in rows.items()},
                note="One regenerated answer per task and policy. Joint credit requires both suites. "
                     "The two suite verdicts always use the same packaged program. Digests compare "
                     "regeneration against the timed run. Truncations are never program matches.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=study.OUTPUT.parent)
    cli.add_argument("--reference", type=Path, default=base.OUTPUT,
                     help="Original timed archive bound to the expanded plan")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--out", type=Path)
    args = cli.parse_args()
    original = args.reference
    read_plan(study.PLAN, original)
    halves = [json.loads((args.directory / f"numeric_half_{i}.json").read_bytes()) for i in range(2)]
    data = json.loads((args.directory / study.OUTPUT.name).read_bytes())
    result = summarize(data, json.loads(original.read_bytes()), halves, partial=args.partial)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
