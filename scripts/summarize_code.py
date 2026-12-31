#!/usr/bin/env python3
"""Recompute paired rates from isolated HumanEval verdicts without running code.

The archive contains verdicts and digests. Regrading individual programs
requires regenerating responses. The stored digests alone cannot do this.
"""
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
from scripts import bench_code as study
from scripts import summarize_counterbalanced as paired
from scripts.summarize_numeric import _check_counters, check_measurement, digest

FROZEN = "d234b6af5935c3ba8740d6cc7fd23c526ba43022d91255056d8f01c3a67c6bdf"
UNEXECUTED = {"length", "empty"}
OUTCOMES = UNEXECUTED | {"killed", "timeout"} | set(study.judge.RESULT.values())


def read_plan(path):
    raw = path.read_bytes()
    if digest(raw) != FROZEN:
        raise ValueError("changes to the frozen code plan")
    plan = json.loads(raw)
    design = [(b["order"], [i["index"] for i in b["items"]]) for b in plan["blocks"]]
    if (design != study.design() or plan["primary"] != study.PRIMARY
            or plan["max_tokens"] != study.CAP or plan["canonical_checks"] != study.TASKS
            or plan["judge_sha256"] != digest(Path(study.judge.__file__).read_bytes())):
        raise ValueError("changed judge or task assignment")
    return plan


def _score(row, name, arm):
    score = check_measurement(row, name, arm, study.CAP)
    result = score.get("outcome")
    executed = result not in UNEXECUTED

    def valid(h):
        return isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)

    if (set(score) != {"outcome", "correct", "truncated", "visible_sha256", "program_sha256"}
            or result not in OUTCOMES or not valid(score["visible_sha256"])
            or (not valid(score["program_sha256"]) if executed else score["program_sha256"] is not None)
            or (executed and score["visible_sha256"] == digest(b""))
            or score["correct"] is not (result == "pass")
            or score["truncated"] is not (result == "length")
            or (result == "length" and row["completion_tokens"] != study.CAP)):
        raise ValueError("invalid grading record")
    if abs(row["total_s"]*1000 - round(row["total_s"]*1000)) > 1e-6:
        raise ValueError("expected millisecond measurements")
    return dict(correct=score["correct"], truncated=score["truncated"], missing=not executed,
                tokens=row["completion_tokens"], total_s=row["total_s"], server_tok_s=row["server_tok_s"],
                ttft_s=row["ttft_ms"]/1000, prompt_tokens=row["prompt_tokens"], ssd_mb_read=row["ssd_mb_read"])


def summarize(data, halves, plan_path=study.PLAN, *, partial=False):
    plan = read_plan(plan_path)
    paired._check_inputs(data, plan_path, plan, halves, controls=study.controls)
    if not re.fullmatch(r"3\.\d+\.\d+", data["manifest"].get("grader_python", "")):
        raise ValueError("missing grading runtime")
    blocks = [{} for _ in plan["blocks"]]
    outcomes = {k: Counter() for k in study.ARMS}
    lengths = {}
    for run in data["runs"]:
        arm = run["mode"]
        rows = {}
        for name, row in run["prompts"].items():
            rows[name] = _score(row, name, arm)
            if lengths.setdefault(name, row["prompt_tokens"]) != row["prompt_tokens"]:
                raise ValueError("inconsistent task lengths")
            outcomes[arm][row["score"]["outcome"]] += 1
        _check_counters(run)
        blocks[run["block"]][arm] = rows
    if not data["complete"]:
        if not partial:
            raise ValueError("incomplete HumanEval study")
        return dict(complete=False, validated_runs=len(data["runs"]))
    result = paired.comparison(plan, blocks, FROZEN, "paired group of 13 or 14 problems")
    if result["n_items"] != study.TASKS:
        raise ValueError("missing items")
    return dict(result, outcomes={k: dict(v) for k, v in outcomes.items()},
                scope="Greedy answers checked against the original tests. All non-pass outcomes "
                      "count against the rate. The missing-answer count denotes ungraded empty "
                      "or truncated answers. Grading time is excluded. Digests cannot be regraded.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=study.OUTPUT.parent)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--out", type=Path)
    args = cli.parse_args()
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
