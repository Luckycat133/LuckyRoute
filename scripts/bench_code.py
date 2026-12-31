#!/usr/bin/env python3
"""All original HumanEval problems, three orders per group, isolated checks.

No text, generated program, reference solution or test harness in the output.
Run --freeze on a new path to audit the plan. The published plan records
the hashes and order checked before the experiment.
"""
from __future__ import annotations

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import code_judge as judge
from luckyroute._safety import atomic_write_text
from scripts import bench_counterbalanced as study
from scripts import bench_numeric as numeric

PLAN = ROOT / "artifacts/code_plan.json"
OUTPUT = ROOT / "benchmarks/results/code_live.json"
ARMS, BLOCKS = study.ARMS, study.BLOCKS
TASKS, CAP = 164, 768
ITEM_SEED, ORDER_SEED = 1759, 2837
DATASET = "OpenAI HumanEval test"
PRIMARY = "uniform_recover minus uniform in tasks passed per request minute"
INSTRUCTION = (
    "Implement the Python function below. Return the complete function, including its "
    "signature and any necessary standard library imports, in one Python code block. "
    "Do not include tests or explanations.\n\n```python\n"
)


def prompt(row):
    return INSTRUCTION + row["prompt"].rstrip("\n") + "\n```"


def design():
    sample = list(range(TASKS))
    random.Random(ITEM_SEED).shuffle(sample)
    orders = list(permutations(ARMS)) * 2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(order), sample[i*TASKS//BLOCKS:(i+1)*TASKS//BLOCKS])
            for i, order in enumerate(orders)]


def make_plan(ds):
    if len(ds) != TASKS:
        raise ValueError("expected all HumanEval tasks")
    groups = []
    seen = set()
    for order, indices in design():
        items = []
        for idx in indices:
            row = ds[idx]
            if row["task_id"] != f"HumanEval/{idx}":
                raise ValueError("unexpected task ID or order")
            h = numeric.digest(prompt(row).encode())
            if h in seen:
                raise ValueError("duplicate problem")
            seen.add(h)
            fields = {f+"_sha256": numeric.digest(row[f].encode())
                      for f in ("test", "entry_point", "canonical_solution")}
            items.append(dict(index=idx, prompt_sha256=h, **fields))
        groups.append(dict(order=order, items=items))
    return dict(dataset=DATASET, primary=PRIMARY, item_seed=ITEM_SEED, order_seed=ORDER_SEED,
                max_tokens=CAP, arms=list(ARMS), blocks=groups,
                judge_sha256=numeric.digest(Path(judge.__file__).read_bytes()),
                canonical_checks=TASKS,
                scoring="One greedy completion. Count only a natural stop with nonempty visible "
                        "answer that passes all original checks in the isolated grader. Keep "
                        "all measured request time. Exclude grading, warmup, start and stop.",
                randomization="Stratify by the original arm's slot. Assign two of the four groups "
                              "in each stratum to uniform before reuse. Enumerate all 216 joint "
                              "assignments for a two-sided reference distribution.")


def grade(row, text, finish):
    if finish not in ("stop", "length"):
        raise ValueError("unexpected finish reason")
    program = None
    if finish == "length":
        outcome = "length"
    elif not text.strip():
        outcome = "empty"
    else:
        prepared = judge.package(row, text)
        program = numeric.digest(prepared["code"].encode())
        outcome = judge.execute(prepared)
    return dict(correct=outcome == "pass", truncated=finish == "length", outcome=outcome,
                visible_sha256=numeric.digest(text.encode()), program_sha256=program)


def check_references(ds):
    judge.preflight()
    for row in ds:
        verdict = grade(row, row["canonical_solution"], "stop")
        if not verdict["correct"]:
            raise RuntimeError(f"canonical check failed at {row['task_id']} ({verdict['outcome']})")


def controls(payload, plan, model=None):
    info = numeric.runtime_manifest(payload, model)
    paths = (Path(__file__), Path(study.__file__), Path(judge.__file__), plan)
    info["sha256"].update({p.name: numeric.digest(p.read_bytes()) for p in paths})
    if model is not None:
        info["grader_python"] = sys.version.split()[0]
    return dict(info, dataset=DATASET, max_tokens=CAP)


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import Dataset

    dataset = Dataset.from_file(str(args.arrow))
    plan = make_plan(dataset)
    if args.freeze:
        if args.plan.exists():
            raise FileExistsError("refusing to overwrite a frozen plan")
        check_references(dataset)
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    if plan != json.loads(args.plan.read_text()):
        raise ValueError("data, judge or protocol differs from the plan")
    print(TASKS, "tasks in", BLOCKS, "groups.", PRIMARY)
    if not args.live:
        if args.check_references:
            check_references(dataset)
            print("All reference programs passed")
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() != args.resume:
        raise FileExistsError("use --resume only with a matching partial run")
    judge.preflight()
    raw = study.inputs()
    manifest = controls(raw, args.plan, args.model_dir / numeric.bench.DEFAULT_MODEL_SPECS[0].name)
    data = (json.loads(args.out.read_text()) if args.resume else
            dict(manifest=manifest, complete=False, runs=[]))
    todo = study.validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("study already complete")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(raw)
        for block, arm, names in todo:
            if block >= todo[0][0] + args.max_blocks:
                break
            prompts = [numeric.bench.DEFAULT_PROMPTS[0]]
            items = {name: dataset[int(name)] for name in names}
            prompts.extend(numeric.bench.BenchmarkPrompt(k, prompt(v), CAP)
                           for k, v in items.items())

            def score(p, text, finish):
                return grade(items[p.name], text, finish)

            result = numeric.serve_arm(arm, f"HumanEval group {block+1}", path, prompts,
                                       args.model_dir, score)
            data["runs"].append(dict(result, block=block))
            data["complete"] = len(data["runs"]) == BLOCKS * len(ARMS)
            study.validate_progress(data, plan, manifest)
            atomic_write_text(args.out, json.dumps(data, indent=2, allow_nan=False)+"\n")
            print("Recorded", block+1, arm, len(data["runs"]), "of", BLOCKS * len(ARMS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow", required=True, type=Path, help="Local original HumanEval Arrow file")
    p.add_argument("--model-dir", type=Path, default=Path(numeric.bench.DEFAULT_MODEL_DIR))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, default=OUTPUT)
    exclusive = p.add_mutually_exclusive_group()
    exclusive.add_argument("--freeze", action="store_true")
    exclusive.add_argument("--live", action="store_true")
    exclusive.add_argument("--check-references", action="store_true")
    p.add_argument("--max-blocks", type=int, default=BLOCKS, choices=range(1, BLOCKS+1))
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
