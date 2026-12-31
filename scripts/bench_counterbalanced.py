#!/usr/bin/env python3
"""A separate three-policy test with every arm order twice, frozen before scoring."""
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
from luckyroute._safety import atomic_write_text
from scripts import bench_numeric as numeric

PLAN = ROOT / "artifacts/counterbalanced_plan.json"
OUTPUT = ROOT / "benchmarks/results/counterbalanced_live.json"
ARMS = ("unpenalized", "uniform", "uniform_recover")
ITEM_SEED, ORDER_SEED = 271828, 7319
BLOCKS, SIZE = 12, 24
PRIMARY = "uniform_recover minus uniform in correct answers per minute"


def design():
    eligible = sorted(set(range(256, 1319)) - set(numeric.indices()))
    sample = random.Random(ITEM_SEED).sample(eligible, BLOCKS * SIZE)
    orders = list(permutations(ARMS)) * 2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(order), sample[b*SIZE:(b+1)*SIZE]) for b, order in enumerate(orders)]


def make_plan(ds):
    if len(ds) != 1319:
        raise ValueError("expected the GSM8K main test split")
    used = set(numeric.serving_pilot()[2]["prompt_sha256"])
    for phase in (0, 1):
        used.update(x["prompt_sha256"] for x in numeric.make_split(ds, phase)[2])
    groups = []
    for order, indices in design():
        items = []
        for idx in indices:
            row = ds[idx]
            h = numeric.digest((row["question"] + numeric.SUFFIX).encode())
            if h in used:
                raise ValueError("repeated question or calibration overlap")
            used.add(h)
            items.append(dict(index=idx, prompt_sha256=h,
                              answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode())))
        groups.append(dict(order=order, items=items))
    return dict(dataset="GSM8K main test", primary=PRIMARY, item_seed=ITEM_SEED,
                order_seed=ORDER_SEED, max_tokens=numeric.CAP, arms=list(ARMS), blocks=groups,
                randomization="Condition on original positions. Among four blocks per position choose "
                              "two with uniform before reuse. Enumerate all 216 assignments, two-sided.",
                scoring="Count a natural stop with the correct final numeric marker. Include all request "
                        "time, exclude server setup, warmup and teardown.")


def inputs():
    blocks, tokens, _ = numeric.serving_pilot()
    return (json.dumps(numeric.profiles(blocks, tokens), indent=2, allow_nan=False) + "\n").encode()


def controls(payload, plan, model=None):
    runtime = numeric.runtime_manifest(payload, model)
    runtime["sha256"].update({p.name: numeric.digest(p.read_bytes()) for p in (Path(__file__), plan)})
    return dict(runtime, dataset="GSM8K main test", max_tokens=numeric.CAP)


def validate_progress(data, plan, manifest):
    if data.get("manifest") != manifest:
        raise ValueError("changed host, controls or study plan")
    runs = data["runs"]
    sequence = [(b, arm, [str(i["index"]) for i in block["items"]])
                for b, block in enumerate(plan["blocks"]) for arm in block["order"]]
    if len(runs) > len(sequence) or data.get("complete") is not (len(runs) == len(sequence)):
        raise ValueError("invalid progress marker")
    for row, (index, arm, expected) in zip(runs, sequence):
        if (row.get("block") != index or row.get("mode") != arm or list(row["prompts"]) != expected
                or row.get("profile_verified") is not True or row.get("guard_tier") != numeric.GUARD
                or any("score" not in m or "text_preview" in m for m in row["prompts"].values())):
            raise ValueError("inconsistent order, profile or scored items")
    return sequence[len(runs):]


def run(args):
    from datasets import Dataset

    dataset = Dataset.from_file(str(args.arrow))
    plan = make_plan(dataset)
    if args.freeze:
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
    stored = json.loads(args.plan.read_text())
    if plan != stored:
        raise ValueError("test split or protocol differs from the frozen plan")
    print(BLOCKS, "blocks of", SIZE, "questions.", plan["primary"])
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() != args.resume:
        raise FileExistsError("use --resume only with a matching partial run")
    raw = inputs()
    manifest = controls(raw, args.plan, args.model_dir / numeric.bench.DEFAULT_MODEL_SPECS[0].name)
    data = (json.loads(args.out.read_text()) if args.resume else
            dict(manifest=manifest, complete=False, runs=[]))
    todo = validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("study already complete")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(raw)
        for block, arm, names in todo:
            if block >= todo[0][0] + args.max_blocks:
                break
            prompts = [numeric.bench.DEFAULT_PROMPTS[0]]
            gold = {}
            for name in names:
                item = dataset[int(name)]
                gold[name] = item["answer"]
                prompts.append(numeric.bench.BenchmarkPrompt(name, item["question"]+numeric.SUFFIX, numeric.CAP))

            def score(prompt, text, finish):
                return numeric.grade(text, gold[prompt.name], finish)

            result = numeric.serve_arm(arm, f"Counterbalanced block {block+1}", path, prompts, args.model_dir, score)
            data["runs"].append(dict(result, block=block))
            data["complete"] = len(data["runs"]) == BLOCKS * len(ARMS)
            validate_progress(data, plan, manifest)
            atomic_write_text(args.out, json.dumps(data, indent=2, allow_nan=False)+"\n")
            print("Recorded", block+1, arm, len(data["runs"]), "of", BLOCKS * len(ARMS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow", required=True, type=Path, help="Local GSM8K main test Arrow file")
    p.add_argument("--model-dir", type=Path, default=Path(numeric.bench.DEFAULT_MODEL_DIR))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, default=OUTPUT)
    exclusive = p.add_mutually_exclusive_group()
    exclusive.add_argument("--freeze", action="store_true")
    exclusive.add_argument("--live", action="store_true")
    p.add_argument("--max-blocks", type=int, default=BLOCKS, choices=range(1, BLOCKS+1))
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
