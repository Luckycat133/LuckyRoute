#!/usr/bin/env python3
"""Four fresh processes. Compare short vs ordinary drafts on disjoint questions.

The adapter records cycle geometry only. No expert lists, gate values, prompt
or response text are written. The primary endpoint is exact reproducibility
of streaming fingerprints, including responses that reach the cap.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import epoch_runtime
from luckyroute._safety import atomic_write_text
from scripts import capture_epochs as hooks, bench_counterbalanced as counter, fixed_worker

numeric, bench = hooks.numeric, hooks.bench
PLAN = ROOT/"artifacts/partition_plan.json"
OUTPUT = ROOT/"benchmarks/results/partition_tasks.json"
FROZEN = "20b9143008a3239c50a3b76188f3f93dc6a6e17e6f37655cac5ec0073d21c6c9"
N, SEED = 40, 5443
ORDER = ("epoch_short", "call", "call_short", "epoch")
BANNER = "[LuckyRoute] fixed partition study "
PRIMARY = ("Carry minus Reset in the share of questions with equal fingerprints across draft schedules. "
           "Equality requires matching streamed text digest, visible content digest, token count and stop status. "
           "Include every question, even if truncated.")


def indices():
    used = set(numeric.indices())
    for _, block in counter.design():
        used.update(block)
    return random.Random(SEED).sample(sorted(set(range(256, 1319))-used), N)


def make_plan(ds):
    existing = counter.make_plan(ds)
    prior = set(numeric.serving_pilot()[2]["prompt_sha256"])
    prior.update(item["prompt_sha256"] for block in existing["blocks"] for item in block["items"])
    for half in range(2):
        prior.update(item["prompt_sha256"] for item in numeric.make_split(ds, half)[2])
    items = []
    for idx in indices():
        row = ds[idx]
        h = numeric.digest((row["question"]+numeric.SUFFIX).encode())
        if h in prior:
            raise ValueError("repeated prompt")
        prior.add(h)
        items.append(dict(index=idx, prompt_sha256=h,
                          answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode())))
    return dict(dataset=existing["dataset"], items=items, seed=SEED, order=list(ORDER),
                max_tokens=numeric.CAP, primary=PRIMARY, profile=hooks.ARM,
                draft_limit=[7, 1], group=hooks.ep.WIDTH)


def read_plan(path=PLAN):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected partition plan")
    plan = json.loads(raw)
    if ([item["index"] for item in plan["items"]] != indices() or plan["primary"] != PRIMARY
            or plan["order"] != list(ORDER) or plan["seed"] != SEED or plan["max_tokens"] != numeric.CAP
            or plan["group"] != hooks.ep.WIDTH or plan["profile"] != hooks.ARM):
        raise ValueError("changed protocol")
    return plan


def controls(plan, model=None):
    env, _, payload = hooks.plan(model=model)
    env.update(dataset=plan["dataset"], items=plan["items"], phase=0, order=list(ORDER),
               max_tokens=numeric.CAP, modes=list(ORDER), frozen=FROZEN,
               evidence="Greedy fixed-mask serving with verifier cycle counters. Timing excluded.")
    for src in (Path(__file__), Path(epoch_runtime.__file__), Path(counter.__file__), Path(fixed_worker.__file__)):
        env["sha256"][src.name] = numeric.digest(src.read_bytes())
    return env, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.omlx_plugin import load_profile_runtime

    carry, short = hooks.settings(mode)
    rt = load_profile_runtime(*args, **kwargs)
    if not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,)*hooks.cap.LAYERS:
        raise RuntimeError("expected the frozen uniform-recovery profile")
    trace = (Path(folder)/"calls.bin").open("xb", buffering=0)

    def record(step, width, kept):
        trace.write((b"\0" if step == 0 else b"")+bytes([(width << 4) | kept]))

    adapter = epoch_runtime.VerifierAdapter(rt, bg, mx, carry=carry, short=short, observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER + mode, flush=True)
    return rt


decode = fixed_worker.decode


def checkpoint(out, data, plan):
    """Keep a failed audit separate from the last validated arm."""
    from scripts.summarize_partition_tasks import validate

    if any("text_preview" in row for run in data["runs"] for row in run["prompts"].values()):
        raise ValueError("cannot archive unscored text")
    payload = json.dumps(data, indent=2, allow_nan=False)+"\n"
    try:
        validate(data, plan, partial=True)
    except (ValueError, KeyError, AssertionError, TypeError):
        candidate = out.with_suffix(out.suffix+".unverified")
        atomic_write_text(candidate, payload)
        print("Validation failed. Isolated for review at", candidate, file=sys.stderr)
        raise
    atomic_write_text(out, payload)


def serve(mode, spec, model_dir, prompts, gold, payload):
    result, raw = fixed_worker.serve(0, mode, spec, model_dir, prompts, gold, payload,
                                     module="bench_partition_tasks", banner=BANNER,
                                     description="Fixed-mask GSM8K verifier schedules")
    records = decode(raw, len(prompts))
    for r, record in zip(result["prompts"].values(), records):
        if len(record) != 2*r["mtp_cycles"]:
            raise ValueError("verifier step and server cycle count differ")
        r["partition"] = record
    result["prompts"].pop("warmup")
    return result


def run(args):
    from datasets import Dataset

    ds = Dataset.from_file(str(args.arrow))
    plan = make_plan(ds)
    if args.freeze:
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
        print(numeric.digest(args.plan.read_bytes()))
        return
    if plan != read_plan(args.plan):
        raise ValueError("different dataset")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.model_dir/spec.name)
    print("Fixed logical mask,", N, "questions.", PRIMARY)
    if not args.live:
        return
    if args.resume != args.out.exists():
        raise FileExistsError("use a fresh path or --resume for an unfinished study")
    data = json.loads(args.out.read_text()) if args.resume else dict(manifest=manifest, runs=[], complete=False)
    done = len(data["runs"])
    if (data["manifest"] != manifest or data["complete"] or done >= len(ORDER)
            or [r["mode"] for r in data["runs"]] != list(ORDER[:done])):
        raise ValueError("different or completed study")
    from scripts.summarize_partition_tasks import validate
    prompts = [bench.DEFAULT_PROMPTS[0]]
    gold = {}
    for idx in indices():
        row = ds[idx]
        prompts.append(bench.BenchmarkPrompt(str(idx), row["question"]+numeric.SUFFIX, numeric.CAP))
        gold[str(idx)] = row["answer"]
    if done:
        validate(data, plan, partial=True)
    for mode in ORDER[done:done+args.max_arms]:
        result = serve(mode, spec, args.model_dir, prompts, gold, payload)
        data["runs"].append(result)
        data["complete"] = len(data["runs"]) == len(ORDER)
        checkpoint(args.out, data, plan)
        print(mode, len(result["prompts"]), "scored requests, counters verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    p.add_argument("--arrow", required=True, type=Path)
    p.add_argument("--plan", type=Path, default=PLAN)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--live", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-arms", type=int, default=len(ORDER), choices=range(1, len(ORDER)+1))
    run(p.parse_args())
