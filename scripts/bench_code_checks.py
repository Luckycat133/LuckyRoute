#!/usr/bin/env python3
"""Regenerate the original tasks and run two test suites on each stopped answer.

Keep the original plan and measurements immutable. Use the same candidate
bytes in two independent workers and store digests and outcomes only.
The expanded checks come from evalplus/humanevalplus on Hugging Face.
This uses the dataset's test field with one documented repair, not the
official EvalPlus runner. It is a test sensitivity check, not a speed test.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import extended_judge
from luckyroute._safety import atomic_write_text
from scripts import bench_code as base
from scripts import summarize_code as previous

numeric = base.numeric
digest = numeric.digest
PLAN = ROOT / "artifacts/code_checks_plan.json"
OUTPUT = ROOT / "benchmarks/results/code_checks_live.json"
DATASET = "evalplus/humanevalplus test"
REVISION = "d32357cf319e50e9c8d8dab5ea876c72b0fd321b"
REPAIR = 32
BEFORE = "assert _poly(*candidate(*inp), inp) <= 0.0001"
AFTER = "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001"
PRIMARY = "Count original passes rejected by the additional tests on the same regenerated program"


def tests(index, raw):
    """Match EvalPlus's find_zero residual check without editing local data."""
    if index == REPAIR:
        if raw.count(BEFORE) != 1:
            raise ValueError("unexpected find_zero test")
        return raw.replace(BEFORE, AFTER)
    return raw


def make_plan(original, expanded, archive=base.OUTPUT):
    if base.make_plan(original) != previous.read_plan(base.PLAN):
        raise ValueError("unexpected original task set")
    if len(expanded) != base.TASKS:
        raise ValueError("missing additional checks")
    items = []
    for i, (a, b) in enumerate(zip(original, expanded)):
        if (a["task_id"] != b["task_id"] or a["entry_point"] != b["entry_point"]
                or (a["prompt"] != b["prompt"]) != (i == 115)
                or (i == REPAIR and b["entry_point"] != "find_zero")):
            raise ValueError(f"unexpected expanded item at {i}")
        fields = {k+"_sha256": digest(b[k].encode()) for k in
                  ("prompt", "test", "canonical_solution", "entry_point")}
        items.append(dict(index=i, checks_sha256=digest(tests(i, b["test"]).encode()), **fields))
    return dict(
        dataset=DATASET, revision=REVISION, items=items, primary=PRIMARY,
        source_plan_sha256=previous.FROZEN, previous_sha256=digest(archive.read_bytes()),
        expanded_worker_sha256=digest(Path(extended_judge.__file__).read_bytes()),
        generator_sha256=digest(Path(__file__).read_bytes()),
        repair=dict(index=REPAIR, before=BEFORE, after=AFTER),
        expanded_limits=dict(cpu_seconds=extended_judge.CPU, wall_seconds=extended_judge.WALL,
                             memory_bytes=base.judge.MEMORY, payload_bytes=extended_judge.LIMIT),
        reference_passes=base.TASKS, negative_assertions=base.TASKS, controls_per_suite=True,
        scoring="Preserve prompts, order, policies, cap and original grading. Also run the "
                "expanded checks on the identical packaged program. Count both passes for "
                "joint credit. Empty or truncated answers get no credit. Also omit item 32 "
                "from both suites as a sensitivity check. Compare program digests separately "
                "from whole-response digests. Report counts only, no new timing estimates.")


def check_controls(original, expanded):
    base.judge.preflight()
    extended_judge.preflight()
    failures = []
    for i, (a, b) in enumerate(zip(original, expanded)):
        negative = f"def {a['entry_point']}(*args, **kwargs):\n    raise AssertionError"
        for suite, worker, row in (
                ("original", base.judge, a),
                ("expanded", extended_judge, dict(b, test=tests(i, b["test"])))):
            for source, expected in ((row["canonical_solution"], "pass"), (negative, "assertion")):
                verdict = worker.execute(base.judge.package(row, source))
                if verdict != expected:
                    failures.append((i, suite, expected, verdict))
        if (i+1) % 32 == 0:
            print("Checked", i+1, "pairs of suites", flush=True)
    if failures:
        raise RuntimeError(f"failed controls (task, suite, expected, observed) {failures}")
    print("Both suites passed all positive and negative controls", flush=True)


def grade(row, checks, text, finish):
    score = base.grade(row, text, finish)
    outcome = score["outcome"]
    if score["program_sha256"] is not None:
        candidate = base.judge.package(row, text)
        if digest(candidate["code"].encode()) != score["program_sha256"]:
            raise ValueError("candidate bytes changed between graders")
        outcome = extended_judge.execute(dict(candidate, tests=checks))
    return dict(score, extended_outcome=outcome)


def progress(data, plan, manifest, metadata):
    if data.get("checks") != metadata:
        raise ValueError("changed test plan or grader")
    todo = base.study.validate_progress(data, plan, manifest)
    for run in data["runs"]:
        for name, row in run["prompts"].items():
            previous._score(row, name, run["mode"])
            extended = row.get("extended_outcome")
            first = row["score"]["outcome"]
            if (extended not in previous.OUTCOMES
                    or (first in previous.UNEXECUTED or extended in previous.UNEXECUTED)
                    and first != extended):
                raise ValueError("missing or inconsistent paired verdict")
    return todo


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import Dataset

    original = Dataset.from_file(str(args.arrow))
    expanded = Dataset.from_file(str(args.expanded))
    plan = make_plan(original, expanded)
    if args.freeze:
        if args.plan.exists():
            raise FileExistsError("refusing to replace a frozen plan")
        check_controls(original, expanded)
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    if plan != json.loads(args.plan.read_text()):
        raise ValueError("changed data, source run, protocol or worker")
    if not args.live:
        if args.check_references:
            check_controls(original, expanded)
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() != args.resume:
        raise FileExistsError("use --resume only with a matching partial run")

    import numpy as np
    base.judge.preflight()
    extended_judge.preflight()
    protocol = previous.read_plan(base.PLAN)
    raw = base.study.inputs()
    manifest = base.controls(raw, base.PLAN, args.model_dir / numeric.bench.DEFAULT_MODEL_SPECS[0].name)
    if manifest != json.loads(base.OUTPUT.read_bytes())["manifest"]:
        raise ValueError("changed serving or original grading configuration")
    metadata = dict(plan_sha256=digest(args.plan.read_bytes()), numpy=np.__version__)
    data = (json.loads(args.out.read_text()) if args.resume else
            dict(manifest=manifest, checks=metadata, complete=False, runs=[]))
    todo = progress(data, protocol, manifest, metadata)
    if not todo:
        raise ValueError("study already complete")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(raw)
        for block, arm, names in todo:
            if block >= todo[0][0] + args.max_blocks:
                break
            items = {k: original[int(k)] for k in names}
            checks = {k: tests(int(k), expanded[int(k)]["test"]) for k in names}
            prompts = [numeric.bench.DEFAULT_PROMPTS[0]]
            prompts.extend(numeric.bench.BenchmarkPrompt(k, base.prompt(row), base.CAP)
                           for k, row in items.items())

            def score(p, text, finish):
                return grade(items[p.name], checks[p.name], text, finish)

            result = numeric.serve_arm(arm, f"Paired program checks {block+1}", path, prompts,
                                       args.model_dir, score)
            for row in result["prompts"].values():
                row["extended_outcome"] = row["score"].pop("extended_outcome")
            data["runs"].append(dict(result, block=block))
            data["complete"] = len(data["runs"]) == base.BLOCKS * len(base.ARMS)
            progress(data, protocol, manifest, metadata)
            atomic_write_text(args.out, json.dumps(data, indent=2, allow_nan=False)+"\n")
            print("Recorded", block+1, arm, len(data["runs"]), "of", base.BLOCKS*len(base.ARMS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow", required=True, type=Path, help="Local original HumanEval Arrow file")
    p.add_argument("--expanded", required=True, type=Path, help="Local HumanEval+ Arrow file")
    p.add_argument("--model-dir", type=Path, default=Path(numeric.bench.DEFAULT_MODEL_DIR))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, default=OUTPUT)
    exclusive = p.add_mutually_exclusive_group()
    exclusive.add_argument("--freeze", action="store_true")
    exclusive.add_argument("--live", action="store_true")
    exclusive.add_argument("--check-references", action="store_true")
    p.add_argument("--max-blocks", type=int, default=base.BLOCKS, choices=range(1, base.BLOCKS+1))
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
