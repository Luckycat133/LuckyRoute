#!/usr/bin/env python3
"""Pair real victim exclusions with a shadow observer on fixed-placement routing.

Each arm owns a new isolated process. The temporary plugin is visible only
to this process. The single-file checkpoint stores scores, digests, counters
and verifier IDs and evictions. No generated text or gate scores are saved.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import random
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import epoch_runtime, physical_trace as trace, pin_metal, pin_runtime
from scripts import bench_partition_tasks as partition, capture_epochs as hooks, fixed_worker

numeric, bench = hooks.numeric, hooks.bench
PLAN = ROOT/"artifacts/pin_serving_plan.json"
OUTPUT = ROOT/"artifacts/pin_serving.zip"
FROZEN = "71a82987feb01a61a8ddc5b552630ca9f459aae2e7e3a51d4c78940835eb59e0"
BLOCKS, SIZE, LIMIT = 12, 8, 48
ITEM_SEED, ORDER_SEED = 752083, 491101
ARMS = ("plain", "guard", "short")
BANNER = "[LuckyRoute] physical verifier trace "
PRIMARY = ("Total verifier demand misses with physical protection minus those under ordinary replacement. "
           "Both use the same fixed-mask recency router and normal draft schedule. "
           "Include all scored requests and all rejected inputs. Exclude prefill, warmup and timing.")


def design():
    used = set(numeric.indices()) | set(partition.indices())
    for _, items in partition.counter.design():
        used.update(items)
    eligible = sorted(set(range(256, 1319)) - used)
    items = random.Random(ITEM_SEED).sample(eligible, BLOCKS*SIZE+2)
    orders = list(permutations(ARMS))*2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(o), items[i*SIZE:(i+1)*SIZE]) for i, o in enumerate(orders)], items[-2:]


def make_plan(ds):
    prior = partition.make_plan(ds)
    seen = set(numeric.serving_pilot()[2]["prompt_sha256"])
    seen.update(x["prompt_sha256"] for x in prior["items"])
    for phase in (0, 1):
        seen.update(x["prompt_sha256"] for x in numeric.make_split(ds, phase)[2])
    for block in partition.counter.make_plan(ds)["blocks"]:
        seen.update(x["prompt_sha256"] for x in block["items"])

    def item(idx):
        row = ds[idx]
        h = numeric.digest((row["question"]+numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("repeated prompt")
        seen.add(h)
        return dict(index=idx, prompt_sha256=h, answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode()))

    seq, pilot = design()
    return dict(dataset=prior["dataset"], primary=PRIMARY, item_seed=ITEM_SEED, order_seed=ORDER_SEED,
                max_tokens=numeric.CAP, limit=LIMIT, profile=hooks.ARM,
                randomization="Condition on the short schedule slot, keeping all order multiplicities. "
                              "Two-sided exact randomization test over 216 assignments.",
                blocks=[dict(order=o, items=list(map(item, ids))) for o, ids in seq],
                pilot=dict(order=["guard", "plain", "short"], items=list(map(item, pilot))))


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected physical protection plan")
    plan = json.loads(raw)
    seq, extra = design()
    if ([(b["order"], [x["index"] for x in b["items"]]) for b in plan["blocks"]] != seq
            or [x["index"] for x in plan["pilot"]["items"]] != extra
            or plan["primary"] != PRIMARY or plan["limit"] != LIMIT or plan["profile"] != hooks.ARM
            or plan["max_tokens"] != numeric.CAP):
        raise ValueError("changed design")
    return dict(plan, blocks=[plan["pilot"]]) if pilot else plan


def controls(plan, pilot, model=None):
    env, _, payload = hooks.plan(model=model)
    del env["items"], env["epoch_width"]
    env.update(dataset=plan["dataset"], max_tokens=numeric.CAP, modes=list(ARMS), pilot=pilot,
               limit=LIMIT, frozen=FROZEN, evidence="Greedy verifier slot audit. No timing inference.")
    for module in (epoch_runtime, trace, pin_runtime, pin_metal, partition, fixed_worker):
        p = Path(module.__file__)
        env["sha256"][p.name] = numeric.digest(p.read_bytes())
    env["sha256"][Path(__file__).name] = numeric.digest(Path(__file__).read_bytes())
    return env, payload


def config(payload):
    profile = json.loads(payload)["profiles"][hooks.ARM]
    caps = profile["caps_050"]
    hot = np.zeros((hooks.cap.LAYERS, hooks.cap.EXPERTS), dtype=bool)
    for i, ids in enumerate(profile["logical_residents"]):
        hot[i, ids] = True
    if (hot.sum(1).tolist() != caps or min(caps) < LIMIT+hooks.cap.K*8
            or profile["reuse_uniform_delta"] != hooks.trial.UNIFORM_DELTA):
        raise ValueError("unsupported capacity or recovery policy")
    return dict(caps=caps, hot=hot, k=hooks.cap.K, limit=LIMIT)


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.deepseek_v41.moe_offload import _ExpertSlots
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if (mode not in ARMS or not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,)*hooks.cap.LAYERS):
        raise RuntimeError("expected the frozen uniform-recovery profile")
    stream = (Path(folder)/"calls.bin").open("xb", buffering=0)

    def record(step, width, kept, events):
        frame = trace.pack(step, width, kept, events)
        if stream.write(frame) != len(frame):
            raise OSError("short write to verifier trace")

    adapter = pin_runtime.PhysicalAdapter(rt, bg, mx, _ExpertSlots, limits=(LIMIT,)*hooks.cap.LAYERS,
                                protect=mode != "plain", short=mode == "short", observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER+mode, flush=True)
    return rt


def serve(block, mode, spec, model_dir, prompts, gold, payload):
    result, raw = fixed_worker.serve(block, mode, spec, model_dir, prompts, gold, payload,
                                     module="bench_pin_serving", banner=BANNER,
                                     description="Physical protection")
    rows = result["prompts"]
    c = config(payload)
    spans = list(trace.requests(raw, [r["mtp_cycles"] for r in rows.values()],
                                caps=c["caps"], k=c["k"], experts=c["hot"].shape[1]))
    rows.pop("warmup")
    traces = {}
    for (name, row), (span, _) in zip(rows.items(), spans[1:]):
        if "text_preview" in row or "score" not in row:
            raise ValueError("cannot archive unscored text")
        row["trace_sha256"] = numeric.digest(span)
        traces[member(block, mode, name)] = span
    return dict(result, block=block), traces


def member(block, mode, name):
    return f"{block:02}/{mode}/{name}.bin"


def read(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or "measurements.json" not in names:
            raise ValueError("missing or duplicate entries")
        doc = json.loads(archive.read("measurements.json"))
        return doc, {name: archive.read(name) for name in names if name != "measurements.json"}


def save(path, data, traces):
    payload = json.dumps(data, indent=2, allow_nan=False)+"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("measurements.json", payload)
            for name, span in traces.items():
                archive.writestr(name, span)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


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
        raise ValueError("different dataset or protocol")
    plan = read_plan(args.plan, pilot=args.pilot)
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir/spec.name)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    config(payload)
    if not args.live:
        return
    from scripts.summarize_pin_serving import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a fresh path or --resume to continue a partial study")
    data, traces = read(args.out) if args.resume else (dict(manifest=manifest, runs=[], complete=False), {})
    todo = partition.counter.validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("completed study")
    if args.resume:
        validate(data, traces, plan, partial=True, pilot=args.pilot)
    for block, mode, names in todo:
        if block >= todo[0][0]+args.max_blocks:
            break
        prompts = [bench.DEFAULT_PROMPTS[0]]
        gold = {}
        for name in names:
            item = ds[int(name)]
            prompts.append(bench.BenchmarkPrompt(name, item["question"]+numeric.SUFFIX, numeric.CAP))
            gold[name] = item["answer"]
        result, records = serve(block, mode, spec, args.model_dir, prompts, gold, payload)
        data["runs"].append(result)
        traces.update(records)
        data["complete"] = len(data["runs"]) == len(plan["blocks"])*len(ARMS)
        try:
            validate(data, traces, plan, partial=True, pilot=args.pilot, newest=True)
        except Exception:
            save(args.out.with_suffix(".unverified.zip"), data, traces)
            raise
        save(args.out, data, traces)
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

