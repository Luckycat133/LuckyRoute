#!/usr/bin/env python3
"""Run a fresh three-way test of forecast eviction in a private worker."""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import permutations
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import eviction_forecast, forecast_runtime
from scripts import (bench_pin_serving as physical, bench_prior_serving as prior,
                     fixed_worker, replay_eviction_forecast as replay)

numeric, bench, hooks = physical.numeric, physical.bench, physical.hooks
PLAN = ROOT/"artifacts/forecast_serving_plan.json"
OUTPUT = ROOT/"artifacts/forecast_serving.zip"
CALIBRATION = ROOT/"artifacts/epochs_epoch.npz"
FROZEN = "bba5718a5fff9bf07ecae04d1312c7d3622a58010a88106824aaaedf3f72fc66"
ARMS = ("plain", "forecast", "roster")
BLOCKS, SIZE = 12, 6
ITEM_SEED, ORDER_SEED = 221893, 993371
BANNER = "[LuckyRoute] independent replacement "
PRIMARY = ("Total verifier misses with the independent eight-call forecast minus the ordinary loader. "
           "All assigned questions and all verifier calls, including rejected inputs. "
           "Exclude warmup and prefill. Test the sharp null conditional on roster slots, "
           "preserving order multiplicities (two-sided, 216 balanced assignments).")


def excluded():
    indices = set(numeric.indices()) | set(physical.partition.indices())
    for _, ids in physical.partition.counter.design():
        indices.update(ids)
    for design in (physical.design, prior.design):
        groups, pilot = design()
        indices.update(pilot)
        for _, ids in groups:
            indices.update(ids)
    return indices


def design():
    eligible = sorted(set(range(256, 1319))-excluded())
    items = random.Random(ITEM_SEED).sample(eligible, BLOCKS*SIZE+2)
    orders = list(permutations(ARMS))*2
    random.Random(ORDER_SEED).shuffle(orders)
    return [(list(o), items[i*SIZE:(i+1)*SIZE]) for i, o in enumerate(orders)], items[-2:]


def fit():
    _, _, payload = hooks.plan()
    return replay.train(CALIBRATION, numeric.serving_pilot()[0], physical.config(payload)["hot"])


def make_plan(dataset):
    if len(dataset) != 1319:
        raise ValueError("expected GSM8K main test")
    seen = set(numeric.serving_pilot()[2]["prompt_sha256"])

    def item(index):
        row = dataset[index]
        h = numeric.digest((row["question"]+numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("overlapping prompt")
        seen.add(h)
        return dict(index=index, prompt_sha256=h,
                    answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode()))

    for index in sorted(excluded()):
        item(index)
    groups, pilot = design()
    table, training = fit()
    return dict(dataset=prior.make_plan(dataset)["dataset"], primary=PRIMARY,
                item_seed=ITEM_SEED, order_seed=ORDER_SEED, max_tokens=numeric.CAP,
                limit=physical.LIMIT, profile=hooks.ARM, table=table.tolist(), training=training,
                secondary="Whole-request and non-verifier misses, group position, response and route "
                          "agreement, and paired comparisons to roster membership with recency ties.",
                blocks=[dict(order=order, items=list(map(item, ids))) for order, ids in groups],
                pilot=dict(order=["forecast", "roster", "plain"], items=list(map(item, pilot))))


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected forecast protocol")
    doc = json.loads(raw)
    seq, pilot_ids = design()
    table = np.asarray(doc["table"], dtype="<u2")
    if ([(b["order"], [x["index"] for x in b["items"]]) for b in doc["blocks"]] != seq
            or [x["index"] for x in doc["pilot"]["items"]] != pilot_ids
            or doc["primary"] != PRIMARY or doc["profile"] != hooks.ARM
            or doc["limit"] != physical.LIMIT or doc["max_tokens"] != numeric.CAP
            or table.shape != (560,) or numeric.digest(table.tobytes()) != doc["training"]["table_sha256"]):
        raise ValueError("changed forecast study")
    return dict(doc, blocks=[doc["pilot"]]) if pilot else doc


def controls(plan, pilot, model=None):
    manifest, payload = physical.controls(plan, pilot, model)
    manifest.update(modes=list(ARMS), frozen=FROZEN, evidence="Real verifier evictions, no timing claims.")
    for src in (__file__, forecast_runtime.__file__, eviction_forecast.__file__, replay.__file__,
                prior.__file__, CALIBRATION):
        p = Path(src)
        manifest["sha256"][p.name] = numeric.digest(p.read_bytes())
    return manifest, payload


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
        frame = physical.trace.pack(step, width, kept, events)
        if stream.write(frame) != len(frame):
            raise OSError("short write to verifier trace")

    adapter = forecast_runtime.ForecastAdapter(
        rt, bg, mx, _ExpertSlots, limits=(physical.LIMIT,)*hooks.cap.LAYERS, rule=mode,
        table=read_plan()["table"], blocks=numeric.serving_pilot()[0], observe=record)
    fixed_worker.start(adapter, folder)
    print(BANNER+mode, flush=True)
    return rt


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
            "from scripts.bench_forecast_serving import attach\n"
            f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n")
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=hooks.ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profile),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(hooks.trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(mode, f"Forecast group {block+1}", None, env), prompts,
            sys.executable, str(model_dir), bench.DEFAULT_PORT, startup_timeout_s=300, verify_profile=True,
            required_log=[*numeric.required_log_markers(hooks.ARM), BANNER+mode],
            guard_tier=numeric.GUARD, score=score)
        raw = (folder/"calls.bin").read_bytes()
        proposals = fixed_worker.decode((folder/"proposals.bin").read_bytes(), len(prompts))
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    c = physical.config(payload)
    spans = list(physical.trace.requests(raw, [r["mtp_cycles"] for r in rows.values()],
                                        caps=c["caps"], k=c["k"], experts=c["hot"].shape[1]))
    rows.pop("warmup")
    traces = {}
    for (name, row), (span, _), log in zip(rows.items(), spans[1:], proposals[1:]):
        if "text_preview" in row or "score" not in row or len(log) != 2*row["mtp_cycles"]:
            raise ValueError("cannot archive unscored text or incomplete proposals")
        row.update(proposal_log=log, trace_sha256=numeric.digest(span))
        traces[physical.member(block, mode, name)] = span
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
    from scripts.summarize_forecast_serving import validate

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
        data["complete"] = len(data["runs"]) == len(plan["blocks"])*len(ARMS)
        try:
            validate(data, traces, plan, partial=True, pilot=args.pilot, newest=True)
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
