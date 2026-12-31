#!/usr/bin/env python3
"""Same Cache-Prior proposals, original-key reduction order, three histories.

Score separate processes in balanced orders on questions disjoint from
the other serving studies. The primary contrast is carry versus prior.
An independent pilot tests whether the private engine hooks still apply.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import epoch_runtime, prior_metal, prior_runtime
from luckyroute._safety import atomic_write_text
from scripts import (bench_partition_tasks as partition, bench_pin_serving as physical,
                     calibrate_cache_reference as calibration, capture_epochs as hooks, fixed_worker)

numeric, bench = hooks.numeric, hooks.bench
PLAN = ROOT/"artifacts/prior_serving_plan.json"
OUTPUT = ROOT/"benchmarks/results/prior_serving.json"
FROZEN = "6bdb916844c9cbb87d878d45750845a51b177fb98fda70c0d1cbe86078cb85cd"
BLOCKS, SIZE = 12, 16
ITEM_SEED, ORDER_SEED = 460183, 87931
ARMS = ("reset", "prior", "carry")
BANNER = "[LuckyRoute] range-prior verifier "
PRIMARY = ("Carry minus the no-reuse Cache-Prior control in correct answers per minute, "
           "including all request time on incorrect or capped answers and excluding warmup. "
           "Two-sided exact randomization test conditional on reset positions and order counts.")


def design():
    used = set(numeric.indices()) | set(partition.indices())
    physical_blocks, pilot = physical.design()
    used.update(pilot)
    for _, items in partition.counter.design()+physical_blocks:
        used.update(items)
    sample = random.Random(ITEM_SEED).sample(sorted(set(range(256, 1319))-used), BLOCKS*SIZE+2)
    orders = list(permutations(ARMS))*2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(o), sample[i*SIZE:(i+1)*SIZE]) for i, o in enumerate(orders)], sample[-2:]


def boosts():
    spec = calibration.read()
    return tuple(spec["multiplier"]*z for z in spec["layer_range"])


def make_plan(ds):
    if len(ds) != 1319:
        raise ValueError("expected GSM8K main test")
    old = physical.make_plan(ds)
    seen = set(numeric.serving_pilot()[2]["prompt_sha256"])
    seen.update(x["prompt_sha256"] for x in partition.make_plan(ds)["items"])
    for phase in (0, 1):
        seen.update(x["prompt_sha256"] for x in numeric.make_split(ds, phase)[2])
    for block in partition.counter.make_plan(ds)["blocks"]+old["blocks"]+[old["pilot"]]:
        seen.update(x["prompt_sha256"] for x in block["items"])

    def item(idx):
        row = ds[idx]
        h = numeric.digest((row["question"]+numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("overlapping prompt")
        seen.add(h)
        return dict(index=idx, prompt_sha256=h,
                    answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode()))

    seq, pilot = design()
    return dict(dataset=old["dataset"], primary=PRIMARY, item_seed=ITEM_SEED, order_seed=ORDER_SEED,
                max_tokens=numeric.CAP, profile=hooks.ARM, top_protected=1, group=8,
                boosts=list(boosts()), calibration_sha256=numeric.digest(calibration.PATH.read_bytes()),
                blocks=[dict(order=o, items=list(map(item, ids))) for o, ids in seq],
                pilot=dict(order=["carry", "prior", "reset"], items=list(map(item, pilot))))


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected Cache-Prior serving plan")
    plan = json.loads(raw)
    seq, extra = design()
    if ([(b["order"], [x["index"] for x in b["items"]]) for b in plan["blocks"]] != seq
            or [x["index"] for x in plan["pilot"]["items"]] != extra
            or plan["primary"] != PRIMARY or plan["boosts"] != list(boosts())
            or plan["profile"] != hooks.ARM or plan["max_tokens"] != numeric.CAP
            or plan["calibration_sha256"] != numeric.digest(calibration.PATH.read_bytes())):
        raise ValueError("changed design")
    return dict(plan, blocks=[plan["pilot"]]) if pilot else plan


def controls(plan, pilot, model=None):
    env, _, payload = hooks.plan(model=model)
    del env["items"]
    env.update(dataset=plan["dataset"], max_tokens=numeric.CAP, modes=list(ARMS), pilot=pilot,
               frozen=FROZEN, evidence="Greedy generation with fixed logical Cache-Prior on verifier calls.")
    for module in (epoch_runtime, prior_runtime, prior_metal, calibration, partition, physical, fixed_worker):
        p = Path(module.__file__)
        env["sha256"][p.name] = numeric.digest(p.read_bytes())
    for p in (Path(__file__), calibration.PATH):
        env["sha256"][p.name] = numeric.digest(p.read_bytes())
    return env, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,)*hooks.cap.LAYERS:
        raise RuntimeError("expected the fixed reference mask")
    stream = (Path(folder)/"calls.bin").open("xb", buffering=0)

    def record(step, width, kept):
        data = (b"\0" if step == 0 else b"")+bytes([16*width+kept])
        if stream.write(data) != len(data):
            raise OSError("incomplete verifier record")

    adapter = prior_runtime.PriorAdapter(rt, bg, mx, mode=mode, boosts=boosts(), observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER+mode, flush=True)
    return rt


def serve(block, mode, spec, model_dir, prompts, gold, payload):
    result, raw = fixed_worker.serve(block, mode, spec, model_dir, prompts, gold, payload,
                                     module="bench_prior_serving", banner=BANNER, description="Cache-Prior")
    rows = result["prompts"]
    records = partition.decode(raw, len(prompts))
    rows.pop("warmup")
    for row, record in zip(rows.values(), records[1:]):
        if "text_preview" in row or "score" not in row:
            raise ValueError("cannot archive unscored text")
        row["partition"] = record
    return dict(result, block=block)


def run(args):
    from datasets import Dataset

    ds = Dataset.from_file(str(args.arrow))
    expected = make_plan(ds)
    if args.freeze:
        with args.plan.open("x") as f:
            json.dump(expected, f, indent=2, allow_nan=False)
            f.write("\n")
        print(numeric.digest(args.plan.read_bytes()))
        return
    if expected != read_plan(args.plan):
        raise ValueError("wrong dataset or protocol")
    plan = read_plan(args.plan, pilot=args.pilot)
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir/spec.name)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_prior_serving import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an incomplete study")
    data = json.loads(args.out.read_text()) if args.resume else dict(manifest=manifest, runs=[], complete=False)
    todo = partition.counter.validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("completed study")
    if args.resume:
        validate(data, plan, partial=True, pilot=args.pilot)
    for block, mode, names in todo:
        if block >= todo[0][0]+args.max_blocks:
            break
        prompts = [bench.DEFAULT_PROMPTS[0]]
        gold = {}
        for name in names:
            item = ds[int(name)]
            prompts.append(bench.BenchmarkPrompt(name, item["question"]+numeric.SUFFIX, numeric.CAP))
            gold[name] = item["answer"]
        data["runs"].append(serve(block, mode, spec, args.model_dir, prompts, gold, payload))
        data["complete"] = len(data["runs"]) == len(plan["blocks"])*len(ARMS)
        encoded = json.dumps(data, indent=2, allow_nan=False)+"\n"
        try:
            validate(data, plan, partial=True, pilot=args.pilot)
        except Exception:
            atomic_write_text(args.out.with_suffix(".unverified.json"), encoded)
            raise
        atomic_write_text(args.out, encoded)
        print("Recorded", block+1, mode, "arm", len(data["runs"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arrow", required=True, type=Path)
    p.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    p.add_argument("--plan", type=Path, default=PLAN)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--live", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-blocks", type=int, default=BLOCKS, choices=range(1, BLOCKS+1))
    run(p.parse_args())

