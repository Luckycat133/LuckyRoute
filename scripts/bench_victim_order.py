#!/usr/bin/env python3
"""Observe survivor priorities in ordinary verifier calls for later CPU replay."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import victim_order as order
from scripts import bench_ranked_serving as previous, fixed_worker

numeric, bench, hooks, physical = previous.numeric, previous.bench, previous.hooks, previous.physical
PLAN = ROOT/"artifacts/victim_order_plan.json"
OUTPUT = ROOT/"artifacts/victim_order.zip"
FROZEN = "c62788ab59b2661b397d1f65a8e66eac38a4333902fcfa88a9b37e0c7375cd74"
BLOCKS, SIZE, SEED = 3, 7, 906431
BANNER = "[LuckyRoute] private reference priority "
PRIMARY = ("CPU replay on one measured ordinary trajectory per question. Verifier misses under "
           "a rank discount minus fixed, including rejected work. Limit 16 per question. "
           "No timing, prefill, accuracy or end-to-end inference.")
RULES = dict(fixed=[64]*4, discount=[0, 16, 32, 48], reverse=[48, 32, 16, 0],
             head=[0, 64, 64, 64], free=[0]*4)


def design():
    blocks, pilot = previous.design()
    used = previous.excluded().union(pilot, (i for _, ids in blocks for i in ids))
    pool = sorted(set(range(256, 1319))-used)
    if len(pool) != BLOCKS*SIZE + 2:
        raise ValueError("changed eligible population")
    random.Random(SEED).shuffle(pool)
    return [pool[i*SIZE:(i+1)*SIZE] for i in range(BLOCKS)], pool[-2:], used


def make_plan(dataset):
    if len(dataset) != 1319:
        raise ValueError("expected GSM8K main test")
    seq, pilot, used = design()
    seen = set(numeric.serving_pilot()[2]["prompt_sha256"])

    def item(i):
        r = dataset[i]
        h = numeric.digest((r["question"]+numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("repeated question")
        seen.add(h)
        return dict(index=i, prompt_sha256=h, answer_sha256=numeric.digest(numeric.parse_gold(r["answer"]).encode()))

    def group(ids):
        return dict(order=["plain"], items=list(map(item, ids)))

    for i in sorted(used):
        item(i)
    prior = previous.read_plan()
    return dict(primary=PRIMARY, dataset=prior["dataset"], source=previous.FROZEN, seed=SEED,
                table_sha256=prior["table_sha256"], max_tokens=numeric.CAP, limit=physical.LIMIT,
                profile=hooks.ARM, rules=RULES, interval_limit=16, scale=1024,
                remainder="All other reference survivors pay 64 except Free, which charges zero.",
                secondary="Other rules, adverse misses, hole area in calls and release by reference eviction.",
                blocks=list(map(group, seq)), pilot=group(pilot))


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("changed priority protocol")
    plan = json.loads(raw)
    groups, extra, _ = design()
    if ([list(x["index"] for x in g["items"]) for g in plan["blocks"]+[plan["pilot"]]] != groups+[extra]
            or plan["rules"] != RULES or plan["primary"] != PRIMARY
            or plan["source"] != previous.FROZEN or plan["table_sha256"] != previous.read_plan()["table_sha256"]):
        raise ValueError("inconsistent priority protocol")
    return dict(plan, blocks=[plan["pilot"]]) if pilot else plan


def controls(plan, pilot, model=None):
    manifest, payload = physical.controls(plan, pilot, model)
    manifest.update(modes=["plain"], frozen=FROZEN, evidence=PRIMARY)
    for src in (__file__, previous.__file__, order.__file__, previous.source.PLAN,
                previous.source.eviction_forecast.__file__):
        p = Path(src)
        manifest["sha256"][p.name] = numeric.digest(p.read_bytes())
    return manifest, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.deepseek_v41.moe_offload import _ExpertSlots
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if mode != "plain" or not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,)*hooks.cap.LAYERS:
        raise RuntimeError("unexpected verifier profile")
    calls = (Path(folder)/"calls.bin").open("xb", buffering=0)
    ranks = (Path(folder)/"ranks.bin").open("xb", buffering=0)

    def record(step, width, kept, events, priorities):
        frame = physical.trace.pack(step, width, kept, events)
        other = b"".join(order.FRAME.pack(flag, *ids) for flag, ids in priorities)
        if calls.write(frame) != len(frame) or ranks.write(other) != len(other):
            raise OSError("short priority trace write")

    adapter = order.Observer(rt, bg, mx, _ExpertSlots, limits=(physical.LIMIT,)*hooks.cap.LAYERS, observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER+mode, flush=True)
    return rt


def split_frames(raw, counts, layers):
    size = layers * order.FRAME.size
    if (not counts or any(type(n) is not int or n <= 0 for n in counts)
            or len(raw) != sum(counts)*size):
        raise ValueError("incorrect priority frame count")
    pos = 0
    parts = []
    for n in counts:
        parts.append(raw[pos:pos+n*size])
        pos += n*size
    return parts



def serve(block, mode, spec, model_dir, prompts, gold, payload):
    """Keep the earlier worker's import allowlist and hashed source unchanged."""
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
            "from scripts.bench_victim_order import attach\n"
            f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n")
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=hooks.ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profile),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(hooks.trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(mode, f"Survivor priorities {block+1}", None, env), prompts,
            sys.executable, str(model_dir), bench.DEFAULT_PORT, startup_timeout_s=300, verify_profile=True,
            required_log=[*numeric.required_log_markers(hooks.ARM), BANNER+mode],
            guard_tier=numeric.GUARD, score=score)
        raw = (folder/"calls.bin").read_bytes()
        ranks = (folder/"ranks.bin").read_bytes()
        proposals = fixed_worker.decode((folder/"proposals.bin").read_bytes(), len(prompts))
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    c = physical.config(payload)
    spans = list(physical.trace.requests(raw, [r["mtp_cycles"] for r in rows.values()],
                                        caps=c["caps"], k=c["k"], experts=c["hot"].shape[1]))
    parts = split_frames(ranks, [r["mtp_cycles"] for r in rows.values()], len(c["caps"]))
    rows.pop("warmup")
    traces = {}
    for (name, row), (span, _), log, rank in zip(rows.items(), spans[1:], proposals[1:], parts[1:]):
        if "text_preview" in row or "score" not in row or len(log) != 2*row["mtp_cycles"]:
            raise ValueError("cannot archive unscored text or incomplete proposals")
        row.update(proposal_log=log, trace_sha256=numeric.digest(span))
        key = physical.member(block, mode, name)
        traces[key], traces[key+".ranks"] = span, rank
        row["ranks_sha256"] = numeric.digest(rank)
    return dict(result, block=block), traces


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
        raise ValueError("different prompts or calibration data")
    plan = read_plan(args.plan, pilot=args.pilot)
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir/spec.name if args.live else None)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_victim_order import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a fresh path or --resume to continue a partial study")
    data, traces = physical.read(args.out) if args.resume else (dict(manifest=manifest, runs=[], complete=False), {})
    todo = physical.partition.counter.validate_progress(data, plan, manifest)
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
        data["complete"] = len(data["runs"]) == len(plan["blocks"])
        try:
            validate(data, traces, plan, partial=True, pilot=args.pilot)
        except Exception:
            physical.save(args.out.with_suffix(".unverified.zip"), data, traces)
            raise
        physical.save(args.out, data, traces)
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
