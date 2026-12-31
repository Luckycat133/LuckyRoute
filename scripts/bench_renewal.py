#!/usr/bin/env python3
"""Renewal serving benchmark comparing group and rolling verifier reuse on GSM8K train."""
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

from luckyroute import epoch_runtime, rolling_reuse
from luckyroute._safety import atomic_write_text
from scripts import (
    bench_entry,
    bench_entry_replay,
    bench_partition_tasks as partition,
    bench_startup,
    capture_epochs as hooks,
    fixed_worker,
)

bench = hooks.bench
numeric = hooks.numeric

PLAN = ROOT / "artifacts/renewal_plan.json"
OUTPUT = ROOT / "benchmarks/results/renewal_serving.json"
FROZEN = "170e763ed4d58ceedc9e971086e8f9c385d962782b6ab697e20270df79e05984"
ARMS = ("group", "rolling")
BLOCKS, SIZE = 12, 12
PILOT_SIZE = 2
TRAIN_LEN = 7473
ITEM_SEED, ORDER_SEED = 497923, 691324
BANNER = "[LuckyRoute] renewal verifier "
PRIMARY = (
    "Rolling minus group correct answers per minute over all assigned requests, "
    "including cuts and errors, excluding warmups and setup, "
    "under the sharp null that swapping the two policies has no direct or carryover effect; "
    "enumerate 924 balanced orders for the two-sided test."
)


def _plan_indices(plan_doc: dict) -> set[int]:
    out: set[int] = set()
    for blk in plan_doc.get("blocks", ()):
        for item in blk.get("items", ()):
            out.add(int(item["index"]))
    pilot = plan_doc.get("pilot")
    if isinstance(pilot, dict):
        for item in pilot.get("items", ()):
            out.add(int(item["index"]))
    return out


def excluded() -> set[int]:
    return bench_startup.excluded() | _plan_indices(bench_startup.read_plan())


def design():
    excl = excluded()
    eligible = sorted(set(range(TRAIN_LEN)) - excl)
    rng_items = random.Random(ITEM_SEED)
    sampled = rng_items.sample(eligible, BLOCKS * SIZE + PILOT_SIZE)
    chosen_main = sampled[: BLOCKS * SIZE]
    pilot_ids = sampled[BLOCKS * SIZE :]
    seqs = [list(ARMS)] * (BLOCKS // 2) + [list(reversed(ARMS))] * (BLOCKS // 2)
    random.Random(ORDER_SEED).shuffle(seqs)
    groups = [(list(seq), chosen_main[b * SIZE : (b + 1) * SIZE]) for b, seq in enumerate(seqs)]
    return groups, pilot_ids


def _horizons_from_payload(payload: bytes) -> list[int]:
    profile = json.loads(payload)["profiles"][hooks.ARM]
    caps = profile["caps_050"]
    if not isinstance(caps, list) or len(caps) != 40:
        raise ValueError("expected 40 caps_050 entries in frozen profile")
    k = hooks.cap.K
    width = hooks.ep.WIDTH
    horizons = [int(c) // k - width for c in caps]
    if any(not isinstance(h, int) or isinstance(h, bool) or h < 7 for h in horizons):
        raise ValueError("invalid rolling horizon value")
    return horizons


def _plan_prompt_hashes(plan_doc: dict) -> set[str]:
    hashes: set[str] = set()
    for blk in plan_doc.get("blocks", ()):
        for item in blk.get("items", ()):
            if "prompt_sha256" in item:
                hashes.add(item["prompt_sha256"])
    pilot = plan_doc.get("pilot")
    if isinstance(pilot, dict):
        for item in pilot.get("items", ()):
            if "prompt_sha256" in item:
                hashes.add(item["prompt_sha256"])
    return hashes


def make_plan(dataset):
    if len(dataset) != TRAIN_LEN:
        raise ValueError(f"expected GSM8K main train of length {TRAIN_LEN}")
    cal_pilot = numeric.serving_pilot()[2]
    seen = set(cal_pilot["prompt_sha256"])
    entry_plan = bench_entry.read_plan()
    replay_plan = bench_entry_replay.read_plan()
    startup_plan = bench_startup.read_plan()
    startup_hashes = _plan_prompt_hashes(startup_plan)
    for prior in (entry_plan, replay_plan):
        seen |= _plan_prompt_hashes(prior)
    seen |= startup_hashes

    def item(index: int) -> dict:
        row = dataset[index]
        h = numeric.digest((row["question"] + numeric.SUFFIX).encode())
        if h in seen:
            raise ValueError("duplicate or overlapping prompt hash")
        seen.add(h)
        return dict(
            index=index,
            prompt_sha256=h,
            answer_sha256=numeric.digest(numeric.parse_gold(row["answer"]).encode()),
        )

    groups, pilot_ids = design()
    if len(set(pilot_ids)) != PILOT_SIZE:
        raise ValueError("pilot items must be distinct")
    _, _, payload = hooks.plan(model=None)
    horizons = _horizons_from_payload(payload)
    frozen_plan_sha256 = {
        "bench_entry": numeric.digest(Path(bench_entry.PLAN).read_bytes()),
        "bench_entry_replay": numeric.digest(Path(bench_entry_replay.PLAN).read_bytes()),
        "bench_startup": numeric.digest(Path(bench_startup.PLAN).read_bytes()),
    }
    return dict(
        dataset="GSM8K main train",
        dataset_length=TRAIN_LEN,
        primary=PRIMARY,
        secondary=(
            "Split first2 vs remainder, paired 12-group bootstrap, swap, slot, "
            "and warmup checks, whole-engine misses, TTFT, correct, cuts, "
            "throughput, acceptance counters, fingerprint agreement, and 1024 MB swap sensitivity."
        ),
        item_seed=ITEM_SEED,
        order_seed=ORDER_SEED,
        max_tokens=numeric.CAP,
        profile=hooks.ARM,
        horizons=horizons,
        frozen_plan_sha256=frozen_plan_sha256,
        blocks=[dict(order=list(order), items=[item(i) for i in ids]) for order, ids in groups],
        pilot=dict(order=list(reversed(ARMS)), items=[item(i) for i in pilot_ids]),
    )


def read_plan(path=PLAN, *, pilot=False):
    raw = Path(path).read_bytes()
    digest = numeric.digest(raw)
    doc = json.loads(raw)
    seq, pilot_ids = design()
    _, _, payload = hooks.plan(model=None)
    expected_horizons = _horizons_from_payload(payload)
    if (
        doc.get("primary") != PRIMARY
        or doc.get("profile") != hooks.ARM
        or doc.get("item_seed") != ITEM_SEED
        or doc.get("order_seed") != ORDER_SEED
        or len(doc.get("blocks", ())) != BLOCKS
        or [(b["order"], [x["index"] for x in b["items"]]) for b in doc["blocks"]] != seq
        or [x["index"] for x in doc["pilot"]["items"]] != pilot_ids
        or doc["pilot"]["order"] != list(reversed(ARMS))
        or doc.get("dataset") != "GSM8K main train"
        or doc.get("max_tokens") != numeric.CAP
        or doc.get("dataset_length") != TRAIN_LEN
        or doc.get("horizons") != expected_horizons
    ):
        raise ValueError("changed renewal study plan")
    if digest != FROZEN:
        raise ValueError("unexpected renewal protocol")
    return dict(doc, blocks=[doc["pilot"]]) if pilot else doc


def controls(plan, pilot, model=None):
    env, _, payload = hooks.plan(model=model)
    env.pop("items", None)
    horizons = _horizons_from_payload(payload)
    env.update(
        dataset=plan["dataset"],
        max_tokens=numeric.CAP,
        modes=list(ARMS),
        pilot=pilot,
        frozen=FROZEN,
        horizons=horizons,
        evidence="Renewal group vs rolling verifier reuse on GSM8K main train.",
    )
    sha_map = dict(env.get("sha256", {}))
    for module in (
        rolling_reuse,
        epoch_runtime,
        partition,
        partition.counter,
        fixed_worker,
        bench_startup,
        bench_entry,
        bench_entry_replay,
    ):
        p = Path(module.__file__)
        sha_map[p.name] = numeric.digest(p.read_bytes())
    script_path = Path(__file__)
    sha_map[script_path.name] = numeric.digest(script_path.read_bytes())
    env["sha256"] = sha_map
    return env, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.omlx_plugin import load_profile_runtime

    if mode not in ARMS:
        raise ValueError(f"unknown arm mode: {mode}")
    rt = load_profile_runtime(*args, **kwargs)
    if not rt.uniform or rt.limits != (hooks.trial.UNIFORM_DELTA,) * hooks.cap.LAYERS:
        raise RuntimeError("expected the frozen uniform-recovery profile")
    profile_path = os.environ.get("OMLX_HOTROUTE_PROFILES_JSON")
    if not profile_path:
        raise RuntimeError("missing OMLX_HOTROUTE_PROFILES_JSON")
    profile_bytes = Path(profile_path).read_bytes()
    profile_doc = json.loads(profile_bytes)
    expected_caps = profile_doc["profiles"][hooks.ARM]["caps_050"]
    if list(rt.caps) != list(expected_caps):
        raise RuntimeError("profile caps mismatch with runtime")
    horizons = None if mode == "group" else _horizons_from_payload(profile_bytes)
    folder_path = Path(folder)
    calls_stream = (folder_path / "calls.bin").open("xb", buffering=0)

    def record(step, width, kept):
        frame = (b"\0" if step == 0 else b"") + bytes([(width << 4) | kept])
        if calls_stream.write(frame) != len(frame):
            raise OSError("short write to verifier calls stream")

    adapter = epoch_runtime.VerifierAdapter(
        rt,
        bg,
        mx,
        carry=True,
        short=False,
        observe=record,
        horizons=horizons,
    )
    fixed_worker.start(adapter, folder)
    rolling = getattr(adapter, "_rolling", None)
    derived_mode = "rolling" if rolling is not None else "group"
    if derived_mode != mode:
        raise RuntimeError(f"derived adapter mode {derived_mode} does not match requested {mode}")
    actual_horizons = None if rolling is None else list(rolling.horizons)
    (folder_path / "horizons.json").write_text(
        json.dumps({"mode": derived_mode, "horizons": actual_horizons}, allow_nan=False) + "\n"
    )
    print(BANNER + mode, flush=True)
    return rt


def serve(block, mode, spec, model_dir, prompts, gold, payload):
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")

    def score(p, text, finish):
        return dict(
            numeric.grade(text, gold[p.name], finish),
            visible_sha256=numeric.digest(text.encode()),
        )

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        profile = folder / "profiles.json"
        profile.write_bytes(payload)
        pkg = folder / "moe_hotroute"
        pkg.mkdir()
        (pkg / "__init__.py").touch()
        (pkg / "omlx_plugin.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from functools import partial\n"
            "from scripts.bench_renewal import attach\n"
            f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n"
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
            bench.ModeExecutionPlan(mode, f"Renewal group {block + 1}", None, env),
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
        raw_calls = (folder / "calls.bin").read_bytes()
        proposals = fixed_worker.decode((folder / "proposals.bin").read_bytes(), len(prompts))
        recorded_horizons = json.loads((folder / "horizons.json").read_text())
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    partitions = fixed_worker.decode(raw_calls, len(prompts))
    if len(partitions) != len(prompts) or len(proposals) != len(prompts):
        raise RuntimeError("verifier or proposal prompt count mismatch")
    warmup_row = rows.get("warmup")
    if warmup_row is None:
        raise RuntimeError("missing warmup prompt")
    if len(partitions[0]) != 2 * warmup_row["mtp_cycles"] or len(proposals[0]) != 2 * warmup_row["mtp_cycles"]:
        raise RuntimeError("warmup verifier or proposal log count mismatch")
    rows.pop("warmup")
    for row, part, log in zip(rows.values(), partitions[1:], proposals[1:]):
        if "text_preview" in row or "score" not in row or len(log) != 2 * row["mtp_cycles"] or len(part) != 2 * row["mtp_cycles"]:
            raise RuntimeError("invalid score or verifier log")
        row["partition"] = part
        row["proposal_log"] = log
    if not isinstance(recorded_horizons, dict) or "horizons" not in recorded_horizons:
        raise RuntimeError("invalid or missing horizons metadata")
    if recorded_horizons.get("mode") != mode or result.get("mode") != mode:
        raise RuntimeError("mode mismatch between server result and horizons metadata")
    actual = recorded_horizons["horizons"]
    expected = _horizons_from_payload(payload) if mode == "rolling" else None
    if actual != expected:
        raise RuntimeError("horizons mismatch")
    return dict(result, block=block, mode=mode, horizons=actual)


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
    plan = read_plan(args.plan, pilot=args.pilot)
    if expected != read_plan(args.plan):
        raise ValueError("plan does not match expected renewal design")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir / spec.name if args.live else None)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_renewal import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an incomplete study")
    data = (
        json.loads(args.out.read_text())
        if args.resume
        else dict(manifest=manifest, runs=[], complete=False)
    )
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
            prompts.append(bench.BenchmarkPrompt(name, item["question"] + numeric.SUFFIX, numeric.CAP))
            gold[name] = item["answer"]
        data["runs"].append(serve(block, mode, spec, args.model_dir, prompts, gold, payload))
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
