#!/usr/bin/env python3
"""Paired output-budget sensitivity on all previously counterbalanced questions.

This is a post hoc experiment. The original three-policy experiment and
its randomization test stay unchanged. Preserve the relative order of the
two tested policies, including the prompts on which they already agreed.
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

from luckyroute._safety import atomic_write_text
from scripts import bench_counterbalanced as base

numeric = base.numeric
PLAN = ROOT / "artifacts/budget_plan.json"
OUTPUT = ROOT / "benchmarks/results/budget_live.json"
ARMS = base.ARMS[1:]
CAP = 2 * numeric.CAP
SEED, DRAWS = 739375, 10000


def make_plan(source, archive=base.OUTPUT):
    groups = [dict(order=[a for a in b["order"] if a in ARMS], items=b["items"])
              for b in source["blocks"]]
    if (source["max_tokens"] != numeric.CAP or len(groups) != base.BLOCKS
            or any(sorted(b["order"]) != sorted(ARMS) or len(b["items"]) != base.SIZE
                   for b in groups)):
        raise ValueError("unexpected source design")
    return dict(dataset=source["dataset"], arms=list(ARMS), max_tokens=CAP, blocks=groups,
                original_sha256=numeric.digest(archive.read_bytes()),
                original_plan_sha256=numeric.digest(base.PLAN.read_bytes()),
                generator_sha256=numeric.digest(Path(__file__).read_bytes()),
                original_max_tokens=numeric.CAP, scoring=source["scoring"],
                bootstrap=dict(seed=SEED, draws=DRAWS, unit="paired group of 24 prompts"),
                purpose="Post hoc sensitivity. Regenerate all prompts at twice the cap. Compare "
                        "correct counts, truncations and correct answers per minute between policies. "
                        "Cross-tabulate the original and repeat outcomes, including old discordances "
                        "and digest agreement for natural stops. No additional hypothesis test.")


def controls(payload, plan, model=None):
    result = base.controls(payload, base.PLAN, model)
    result["sha256"].update({p.name: numeric.digest(p.read_bytes()) for p in (Path(__file__), plan)})
    result["max_tokens"] = CAP
    return result


def run(args):
    from datasets import Dataset

    ds = Dataset.from_file(str(args.arrow))
    source = base.make_plan(ds)
    if json.loads(base.PLAN.read_bytes()) != source:
        raise ValueError("different questions, answers or allocation")
    plan = make_plan(source)
    if args.freeze:
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    if json.loads(args.plan.read_bytes()) != plan:
        raise ValueError("frozen budget plan differs")
    print(len(plan["blocks"]), "groups of", base.SIZE, "cap", CAP, plan["purpose"])
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() != args.resume:
        raise FileExistsError("use --resume only with a matching partial run")
    profiles = base.inputs()
    manifest = controls(profiles, args.plan, args.model_dir / numeric.bench.DEFAULT_MODEL_SPECS[0].name)
    data = (json.loads(args.out.read_bytes()) if args.resume else
            dict(manifest=manifest, complete=False, runs=[]))
    todo = base.validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("study already complete")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(profiles)
        for block, arm, names in todo:
            if block >= todo[0][0] + args.max_blocks:
                break
            prompts = [numeric.bench.DEFAULT_PROMPTS[0]]
            gold = {}
            for name in names:
                item = ds[int(name)]
                gold[name] = item["answer"]
                prompts.append(numeric.bench.BenchmarkPrompt(name, item["question"] + numeric.SUFFIX, CAP))

            def score(prompt, text, finish):
                return numeric.grade(text, gold[prompt.name], finish)

            result = numeric.serve_arm(arm, f"Budget group {block+1}", path, prompts, args.model_dir, score)
            data["runs"].append(dict(result, block=block))
            total = base.BLOCKS * len(ARMS)
            data["complete"] = len(data["runs"]) == total
            base.validate_progress(data, plan, manifest)
            atomic_write_text(args.out, json.dumps(data, indent=2, allow_nan=False) + "\n")
            print("Recorded", block+1, arm, len(data["runs"]), "of", total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow", required=True, type=Path, help="Local GSM8K main test Arrow file")
    p.add_argument("--model-dir", type=Path, default=Path(numeric.bench.DEFAULT_MODEL_DIR))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, default=OUTPUT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--live", action="store_true")
    p.add_argument("--max-blocks", type=int, default=base.BLOCKS, choices=range(1, base.BLOCKS+1))
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
