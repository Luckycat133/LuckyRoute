#!/usr/bin/env python3
"""Contrast live, static, and entry verifier residency masks on GSM8K main train."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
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

from luckyroute import entry_runtime, epoch_runtime
from luckyroute._safety import atomic_write_text
from scripts import bench_partition_tasks as partition, capture_epochs as hooks, fixed_worker

numeric, bench = hooks.numeric, hooks.bench
PLAN = ROOT / "artifacts/entry_plan.json"
OUTPUT = ROOT / "benchmarks/results/entry_serving.json"
FROZEN = "b229bf5c2c8ff5201430ac01754af5215a2a699ce58fb3a3e181ba971f7b963a"
BLOCKS, SIZE = 12, 18
ITEM_SEED, ORDER_SEED = 981659, 705731
ARMS = ("live", "static", "entry")
CAP = numeric.CAP
BANNER = "[LuckyRoute] entry-mask verifier "
PRIMARY = (
    "Entry minus static in correct answers per minute, counting all request time "
    "including cuts and errors and excluding startup/warmup. Two-sided exact order "
    "randomization conditional on live position and order counts; vs live secondary."
)
LAYERS = getattr(hooks.cap, "LAYERS", 40)
EXPERTS = getattr(hooks.cap, "EXPERTS", 384)


def design():
    excluded = set(numeric.serving_pilot()[2]["indices"])
    pool = [i for i in range(7473) if i not in excluded]
    sample = random.Random(ITEM_SEED).sample(pool, BLOCKS * SIZE + 2)
    orders = list(permutations(ARMS)) * 2
    random.Random(ORDER_SEED).shuffle(orders)
    return ([(list(o), sample[i * SIZE : (i + 1) * SIZE]) for i, o in enumerate(orders)],
            list(ARMS), sample[-2:])


def make_plan(ds):
    if len(ds) != 7473:
        raise ValueError("expected GSM8K main train")
    _, _, pilot_meta = numeric.serving_pilot()
    excluded_indices = set(pilot_meta["indices"])
    seen_hashes = set(pilot_meta["prompt_sha256"])
    seen_indices = set()
    seq, pilot_order, pilot_ids = design()

    def item(idx):
        if idx in excluded_indices or idx in seen_indices:
            raise ValueError("overlapping or duplicate index")
        row = ds[idx]
        h = numeric.digest((row["question"] + numeric.SUFFIX).encode())
        if h in seen_hashes:
            raise ValueError("overlapping prompt hash")
        seen_indices.add(idx)
        seen_hashes.add(h)
        return {
            "index": idx,
            "prompt_sha256": h,
            "answer_sha256": numeric.digest(numeric.parse_gold(row["answer"]).encode()),
        }

    blocks = [{"order": o, "items": [item(i) for i in ids]} for o, ids in seq]
    pilot = {"order": pilot_order, "items": [item(i) for i in pilot_ids]}
    return {
        "dataset": "GSM8K main train",
        "primary": PRIMARY,
        "item_seed": ITEM_SEED,
        "order_seed": ORDER_SEED,
        "max_tokens": CAP,
        "profile": hooks.ARM,
        "group": 8,
        "blocks": blocks,
        "pilot": pilot,
    }


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected entry serving plan")
    plan = json.loads(raw)
    seq, pilot_order, pilot_ids = design()
    if (plan.get("dataset") != "GSM8K main train"
            or [(b["order"], [x["index"] for x in b["items"]]) for b in plan["blocks"]] != seq
            or plan["pilot"]["order"] != pilot_order
            or [x["index"] for x in plan["pilot"]["items"]] != pilot_ids
            or plan.get("primary") != PRIMARY
            or plan.get("profile") != hooks.ARM
            or plan.get("max_tokens") != CAP):
        raise ValueError("changed design")
    return dict(plan, blocks=[plan["pilot"]]) if pilot else plan


def controls(plan, pilot, model=None):
    env, _, payload = hooks.plan(model=model)
    env.pop("items", None)
    env.update(
        dataset=plan["dataset"],
        max_tokens=CAP,
        modes=list(ARMS),
        pilot=pilot,
        frozen=FROZEN,
        evidence="Greedy generation with frozen profile outside verifier; entry mask telemetry only.",
    )
    for module in (
        epoch_runtime,
        entry_runtime,
        partition,
        partition.counter,
        fixed_worker,
    ):
        p = Path(module.__file__)
        env["sha256"][p.name] = numeric.digest(p.read_bytes())
    script_path = Path(__file__)
    env["sha256"][script_path.name] = numeric.digest(script_path.read_bytes())
    return env, payload


def _static_residents_from_payload(payload):
    doc = json.loads(payload)
    arm_cfg = doc["profiles"][hooks.ARM]
    residents = arm_cfg["logical_residents"]
    if not isinstance(residents, list) or len(residents) != LAYERS:
        raise ValueError("missing logical_residents in profile payload")
    masks = np.zeros((LAYERS, EXPERTS), dtype=np.uint8)
    for lid, ids in enumerate(residents):
        if not isinstance(ids, list):
            raise ValueError(f"invalid logical_residents entry at layer {lid}")
        seen = set()
        for eid in ids:
            if type(eid) is not int or not 0 <= eid < EXPERTS:
                raise ValueError(f"invalid expert id at layer {lid}: {eid}")
            if eid in seen:
                raise ValueError(f"duplicate expert id at layer {lid}: {eid}")
            seen.add(eid)
            masks[lid, eid] = 1
    return masks


def _summarize_entry_masks(entry_masks, static_mask):
    if not isinstance(entry_masks, (tuple, list)) or len(entry_masks) != LAYERS:
        raise ValueError("expected per-layer entry_masks tuple")
    stacked = np.zeros((LAYERS, EXPERTS), dtype=np.uint8)
    occupied = []
    overlap = []
    for lid, arr in enumerate(entry_masks):
        vals = np.asarray(arr)
        if vals.dtype.name != "int32" or vals.shape != (EXPERTS,):
            raise ValueError(f"unexpected entry mask shape/dtype at layer {lid}: {vals.shape} {vals.dtype}")
        if not np.all((vals == 0) | (vals == -1)):
            raise ValueError(f"invalid entry mask values at layer {lid}")
        present = (vals == 0).astype(np.uint8, copy=False)
        stacked[lid] = present
        occupied.append(int(present.sum()))
        overlap.append(int(np.logical_and(present, static_mask[lid]).sum()))
    c_order = np.ascontiguousarray(stacked, dtype=np.uint8)
    digest = hashlib.sha256(c_order.tobytes()).hexdigest()
    return {"sha256": digest, "occupied": occupied, "overlap": overlap}


def attach(folder, mode, *args, **kwargs):
    """Attach EntryAdapter and record verifier geometry and entry-mask telemetry.

    Entry-mask telemetry is collected identically across all three arms (including
    warmup) at the first verifier gate (step == 0, after prefill, not before
    prefill), and is distinct from SSD reads or physical residency lookup.
    """
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.entry_runtime import EntryAdapter
    from luckyroute.omlx_plugin import load_profile_runtime

    folder_path = Path(folder)
    payload_path = folder_path / "profiles.json"
    static_mask = _static_residents_from_payload(payload_path.read_bytes())
    rt = load_profile_runtime(*args, **kwargs)
    if not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,) * LAYERS:
        raise RuntimeError("expected the fixed reference mask")

    calls_stream = (folder_path / "calls.bin").open("xb", buffering=0)
    entry_stream = (folder_path / "entry_records.jsonl").open("xb", buffering=0)

    def record_geometry(step, width, kept):
        """Record cycle geometry and, at step == 0, batch-eval entry masks once."""
        raw = (b"\0" if step == 0 else b"") + bytes([16 * width + kept])
        if calls_stream.write(raw) != len(raw):
            raise OSError("incomplete verifier record")
        if step == 0:
            masks = adapter.entry_masks
            mx.eval(*masks)
            summary = _summarize_entry_masks(masks, static_mask)
            line = (json.dumps(summary, separators=(",", ":")) + "\n").encode("utf-8")
            if entry_stream.write(line) != len(line):
                raise OSError("incomplete entry record")

    adapter = EntryAdapter(rt, bg, mx, mode=mode, short=False, observe=record_geometry)
    fixed_worker.start(adapter, folder)
    print(BANNER + mode, flush=True)
    return rt


def serve_entry(block, mode, spec, model_dir, prompts, gold, payload, *, diagnostic=False, masks=None):
    """Serve an entry-mask block; optionally run in diagnostic replay/capture mode."""
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")
    allowed_modes = ("capture", "short", "replay", "replay_short") if diagnostic else ARMS
    if mode not in allowed_modes:
        raise ValueError(f"unsupported mode {mode!r} for diagnostic={diagnostic}")
    is_replay = diagnostic and mode in ("replay", "replay_short")
    if masks is not None and not is_replay:
        raise ValueError("masks are only allowed for diagnostic replay modes")
    expected_mask_bytes = len(prompts) * LAYERS * EXPERTS
    replay_bytes = None
    if is_replay:
        if not isinstance(masks, (bytes, bytearray, memoryview)) or len(masks) != expected_mask_bytes:
            raise ValueError("invalid replay masks buffer length")
        replay_bytes = bytes(masks)

    def score(p, text, finish):
        return dict(numeric.grade(text, gold[p.name], finish),
                    visible_sha256=numeric.digest(text.encode()))

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        profile = folder / "profiles.json"
        profile.write_bytes(payload)
        if is_replay:
            (folder / "input.bin").write_bytes(replay_bytes)
        pkg = folder / "moe_hotroute"
        pkg.mkdir()
        (pkg / "__init__.py").touch()
        if diagnostic:
            plugin_line = (
                "from scripts.entry_replay_worker import attach\n"
                f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n"
            )
        else:
            plugin_line = (
                "from scripts.bench_entry import attach\n"
                f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n"
            )
        (pkg / "omlx_plugin.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from functools import partial\n"
            + plugin_line
        )
        env = dict(
            bench.FULL_STACK_V41_ENV,
            OMLX_V41_PREFETCH_MODE="off",
            OMLX_HOTROUTE_PROFILE=hooks.ARM,
            OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT),
            OMLX_V41_HOT_INIT_ASYNC="0",
            OMLX_HOTROUTE_REPO=tmp,
            OMLX_HOTROUTE_PROFILES_JSON=str(profile),
            OMLX_HOTROUTE_HEAD2_WEIGHTS=str(hooks.trial.HEAD),
        )
        result = bench.run_mode_live(
            spec,
            bench.ModeExecutionPlan(mode, f"Entry mask group {block + 1}", None, env),
            prompts,
            sys.executable,
            str(model_dir),
            bench.DEFAULT_PORT,
            startup_timeout_s=300,
            verify_profile=True,
            required_log=[*numeric.required_log_markers(hooks.ARM), BANNER + mode],
            guard_tier=numeric.GUARD,
            score=score,
        )
        raw = (folder / "calls.bin").read_bytes()
        proposals = fixed_worker.decode((folder / "proposals.bin").read_bytes(), len(prompts))
        entry_rows = [
            json.loads(line)
            for line in (folder / "entry_records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        captured_bytes = None
        if diagnostic and mode == "capture":
            out_path = folder / "output.bin"
            if not out_path.exists():
                raise FileNotFoundError("missing capture output.bin")
            captured_bytes = out_path.read_bytes()
            if len(captured_bytes) != expected_mask_bytes:
                raise ValueError("unexpected capture output.bin length")

    result.pop("env_overrides", None)
    result.pop("omlx_repo", None)
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    for row, log in zip(rows.values(), proposals):
        if len(log) != 2 * row["mtp_cycles"]:
            raise ValueError("proposal and verifier counts differ")
        row["proposal_log"] = log
    records = partition.decode(raw, len(prompts))
    if len(entry_rows) != len(prompts):
        raise ValueError("entry record count differs from prompt count")
    warmup_entry = entry_rows[0]
    rows.pop("warmup")
    measured_rows = list(rows.values())
    measured_records = records[1:]
    measured_entries = entry_rows[1:]
    for row, record, entry in zip(measured_rows, measured_records, measured_entries):
        if "text_preview" in row or "score" not in row:
            raise ValueError("cannot archive unscored text")
        row["partition"] = record
        entry_meta = {
            "sha256": entry["sha256"],
            "occupied": list(entry["occupied"]),
            "overlap": list(entry["overlap"]),
        }
        if diagnostic:
            entry_meta["used_sha256"] = entry["used_sha256"]
        row["entry"] = entry_meta
    out_dict = dict(result, block=block)
    if not diagnostic:
        return out_dict
    chunk_size = LAYERS * EXPERTS
    if mode == "capture":
        recorded_digests = [e.get("sha256") for e in entry_rows]
        chunks = [captured_bytes[i * chunk_size : (i + 1) * chunk_size] for i in range(len(prompts))]
        if any(hashlib.sha256(c).hexdigest() != d for c, d in zip(chunks, recorded_digests)):
            raise ValueError("capture chunk hash mismatch")
    elif is_replay:
        recorded_used_digests = [e.get("used_sha256") for e in entry_rows]
        chunks = [replay_bytes[i * chunk_size : (i + 1) * chunk_size] for i in range(len(prompts))]
        if any(hashlib.sha256(c).hexdigest() != d for c, d in zip(chunks, recorded_used_digests)):
            raise ValueError("replay chunk hash mismatch")
    out_dict["warmup_entry"] = {
        "sha256": warmup_entry["sha256"],
        "occupied": list(warmup_entry["occupied"]),
        "overlap": list(warmup_entry["overlap"]),
        "used_sha256": warmup_entry["used_sha256"],
    }
    return out_dict, captured_bytes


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
    manifest, payload = controls(plan, args.pilot, args.model_dir / spec.name)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_entry import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an incomplete study")
    data = (json.loads(args.out.read_text()) if args.resume
            else {"manifest": manifest, "runs": [], "complete": False})
    todo = partition.counter.validate_progress(data, plan, manifest)
    if not todo:
        raise ValueError("completed study")
    if args.resume:
        validate(data, plan, partial=True, pilot=args.pilot)
    for block, mode, names in todo:
        if block >= todo[0][0] + args.max_blocks:
            break
        prompts = [bench.DEFAULT_PROMPTS[0]]
        gold = {}
        for name in names:
            item = ds[int(name)]
            prompts.append(bench.BenchmarkPrompt(name, item["question"] + numeric.SUFFIX, CAP))
            gold[name] = item["answer"]
        data["runs"].append(serve_entry(block, mode, spec, args.model_dir, prompts, gold, payload))
        data["complete"] = len(data["runs"]) == len(plan["blocks"]) * len(ARMS)
        encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
        try:
            validate(data, plan, partial=True, pilot=args.pilot)
        except Exception:
            atomic_write_text(args.out.with_suffix(".unverified.json"), encoded)
            raise
        atomic_write_text(args.out, encoded)
        print("Recorded", block + 1, mode, "arm", len(data["runs"]), flush=True)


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
    p.add_argument("--max-blocks", type=int, default=BLOCKS, choices=range(1, BLOCKS + 1))
    run(p.parse_args())
