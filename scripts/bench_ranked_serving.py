#!/usr/bin/env python3
"""Time three eviction policies on a separate set of complete requests.

Run each arm on a private server with identical committed-position
routing. Preserve counters and route digests without recording raw IDs.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import random
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import ranked_runtime
from luckyroute._safety import atomic_write_text
from scripts import bench_forecast_serving as source, fixed_worker

numeric, bench, hooks, physical = source.numeric, source.bench, source.hooks, source.physical
PLAN = ROOT/"artifacts/ranked_serving_plan.json"
OUTPUT = ROOT/"benchmarks/results/ranked_serving.json"
FROZEN = "641f43b9ff9a53fa0a11c03086a64dc159371905df8f46bcd974a076695e3690"
ARMS = ("roster", "plain", "forecast")
BLOCKS, SIZE = 12, 18
ITEM_SEED, ORDER_SEED = 142181, 914993
BANNER = "[LuckyRoute] timed replacement "
PRIMARY = ("Total request time in integer milliseconds with the eight-call forecast minus the ordinary "
           "loader. Charge every scored request including failures. Exclude setup, warmup and teardown. "
           "Two-sided conditional randomization preserving the roster positions and all six order counts.")
CYCLE = struct.Struct("<HBBHHH32s")


def excluded():
    old, pilot = source.design()
    return source.excluded() | set(pilot) | {i for _, indices in old for i in indices}


def design():
    eligible = sorted(set(range(256, 1319))-excluded())
    chosen = random.Random(ITEM_SEED).sample(eligible, BLOCKS*SIZE+2)
    orders = list(permutations(ARMS))*2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(o), chosen[b*SIZE:(b+1)*SIZE]) for b, o in enumerate(orders)], chosen[-2:]


def make_plan(dataset):
    if len(dataset) != 1319:
        raise ValueError("expected GSM8K main test")
    previous = source.read_plan()
    seen = set(numeric.serving_pilot()[2]["prompt_sha256"])

    def item(index):
        row = dataset[index]
        h = numeric.digest((row["question"]+numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("duplicate or overlapping prompt")
        seen.add(h)
        return dict(index=index, prompt_sha256=h,
                    answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode()))

    for index in sorted(excluded()):
        item(index)
    groups, pilot = design()
    return dict(
        dataset=previous["dataset"], primary=PRIMARY, item_seed=ITEM_SEED, order_seed=ORDER_SEED,
        max_tokens=numeric.CAP, limit=physical.LIMIT, profile=hooks.ARM, source_plan=source.FROZEN,
        table_sha256=previous["training"]["table_sha256"],
        secondary="Paired group bootstrap, traffic split, task rate, exact route and response agreement, "
                  "order, slot and swap sensitivity. Omit whole groups with a swap increase of at least "
                  "1024 MB on any process in the sensitivity analysis only.",
        blocks=[dict(order=order, items=list(map(item, ids))) for order, ids in groups],
        pilot=dict(order=["plain", "roster", "forecast"], items=list(map(item, pilot))))


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected timed replacement protocol")
    doc = json.loads(raw)
    seq, pilot_ids = design()
    if ([(b["order"], [x["index"] for x in b["items"]]) for b in doc["blocks"]] != seq
            or [x["index"] for x in doc["pilot"]["items"]] != pilot_ids
            or doc["primary"] != PRIMARY or doc["profile"] != hooks.ARM
            or doc["limit"] != physical.LIMIT or doc["max_tokens"] != numeric.CAP
            or doc["source_plan"] != source.FROZEN
            or doc["table_sha256"] != source.read_plan()["training"]["table_sha256"]):
        raise ValueError("changed timed replacement study")
    return dict(doc, blocks=[doc["pilot"]]) if pilot else doc


def controls(plan, pilot, model=None):
    manifest, payload = physical.controls(plan, pilot, model)
    manifest.update(modes=list(ARMS), frozen=FROZEN, evidence="Timed private replacement policies.")
    for src in (__file__, source.__file__, source.PLAN, ranked_runtime.__file__,
                source.eviction_forecast.__file__):
        path = Path(src)
        manifest["sha256"][path.name] = numeric.digest(path.read_bytes())
    return manifest, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.deepseek_v41.moe_offload import _ExpertSlots
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if (mode not in ARMS or not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,)*hooks.cap.LAYERS):
        raise RuntimeError("expected the frozen uniform-recovery profile")
    stream = (Path(folder)/"cycles.bin").open("xb", buffering=0)

    def record(*values):
        if stream.write(CYCLE.pack(*values)) != CYCLE.size:
            raise OSError("incomplete cycle record")

    adapter = ranked_runtime.RankedAdapter(
        rt, bg, mx, _ExpertSlots, limits=(physical.LIMIT,)*hooks.cap.LAYERS, rule=mode,
        table=source.read_plan()["table"], blocks=numeric.serving_pilot()[0], observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER+mode, flush=True)
    return rt


def decode(raw, counts):
    """Include cycle widths, kept counts and all ordered IDs in each digest."""
    if any(type(n) is not int or n <= 0 for n in counts) or len(raw) != sum(counts)*CYCLE.size:
        raise ValueError("wrong number of verifier records")
    records = CYCLE.iter_unpack(raw)
    groups = []
    for count in counts:
        outcomes, h = bytearray(), hashlib.sha256()
        lookups = misses = victims = 0
        for j in range(count):
            step, width, kept, n, m, v, signature = next(records)
            if (j != step or not 1 <= kept <= width <= 8 or not 240 <= n <= 240*width
                    or not v <= m <= n):
                raise ValueError("corrupt cycle order, geometry or counter")
            outcomes.append(16*width+kept)
            lookups += n
            misses += m
            victims += v
            h.update(bytes([width, kept])+signature)
        groups.append(dict(partition=outcomes.hex(), route_sha256=h.hexdigest(),
                           verifier_lookups=lookups, verifier_misses=misses, victims=victims))
    return groups


def serve(block, mode, spec, model_dir, prompts, gold, payload):
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")

    def score(p, text, finish):
        return dict(numeric.grade(text, gold[p.name], finish), visible_sha256=numeric.digest(text.encode()))

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        profile = folder/"profiles.json"
        profile.write_bytes(payload)
        pkg = folder/"moe_hotroute"
        pkg.mkdir()
        (pkg/"__init__.py").touch()
        (pkg/"omlx_plugin.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from functools import partial\n"
            "from scripts.bench_ranked_serving import attach\n"
            f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n")
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=hooks.ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profile),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(hooks.trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(mode, f"Replacement timing group {block+1}", None, env), prompts,
            sys.executable, str(model_dir), bench.DEFAULT_PORT, startup_timeout_s=300, verify_profile=True,
            required_log=[*numeric.required_log_markers(hooks.ARM), BANNER+mode],
            guard_tier=numeric.GUARD, score=score)
        raw = (folder/"cycles.bin").read_bytes()
        proposals = fixed_worker.decode((folder/"proposals.bin").read_bytes(), len(prompts))
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    cycles = decode(raw, [r["mtp_cycles"] for r in rows.values()])
    rows.pop("warmup")
    for row, info, log in zip(rows.values(), cycles[1:], proposals[1:]):
        if "text_preview" in row or "score" not in row or len(log) != 2*row["mtp_cycles"]:
            raise RuntimeError("invalid score or verifier log")
        row.update(info, proposal_log=log)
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
    manifest, payload = controls(plan, args.pilot, args.model_dir/spec.name if args.live else None)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_ranked_serving import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an incomplete study")
    data = json.loads(args.out.read_text()) if args.resume else dict(manifest=manifest, runs=[], complete=False)
    todo = physical.partition.counter.validate_progress(data, plan, manifest)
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

