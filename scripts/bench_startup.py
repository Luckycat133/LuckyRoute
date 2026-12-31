#!/usr/bin/env python3
"""Time startup-switching verifier replacement on GSM8K main train.

Run each arm on a private server with identical committed-position
routing. Track actual runtime rule per request via independent one-byte
records without recording raw prompts, answers, or private paths.
"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import startup_runtime
from luckyroute._safety import atomic_write_text
from scripts import bench_entry, bench_entry_replay, bench_ranked_serving as ranked, fixed_worker

bench = ranked.bench
numeric = ranked.numeric
hooks = ranked.hooks
physical = ranked.physical

PLAN = ROOT / "artifacts/startup_plan.json"
OUTPUT = ROOT / "benchmarks/results/startup_serving.json"
FROZEN = "c165cc9db11080995efd27e8aa2e6074bf1e5fa370bde93ca739575ab420ee36"
ARMS = ("forecast", "plain", "startup")
BLOCKS, SIZE = 12, 18
ITEM_SEED, ORDER_SEED = 269039, 599881
TRAIN_LEN = 7473
SAMPLE_COUNT = 220
BANNER = "[LuckyRoute] startup replacement "
PRIMARY = (
    "Signed total request ms of Startup minus Ordinary over all 216 scored requests "
    "including errors and cuts, excluding startup/warmup/teardown. Two-sided conditional "
    "randomization fixing continuous Forecast positions and order counts. Secondary planned "
    "wall Startup minus continuous Forecast by analogous test; Holm-adjusted over both contrasts."
)
CYCLE = ranked.CYCLE


def _plan_indices(plan_doc: dict) -> set[int]:
    out: set[int] = set()
    for blk in plan_doc["blocks"]:
        for item in blk["items"]:
            out.add(int(item["index"]))
    for item in plan_doc["pilot"]["items"]:
        out.add(int(item["index"]))
    return out


def excluded() -> set[int]:
    cal_indices = set(numeric.serving_pilot()[2]["indices"])
    entry_indices = _plan_indices(bench_entry.read_plan())
    replay_indices = _plan_indices(bench_entry_replay.read_plan())
    return cal_indices | entry_indices | replay_indices


def design():
    excl = excluded()
    eligible = sorted(set(range(TRAIN_LEN)) - excl)
    chosen = random.Random(ITEM_SEED).sample(eligible, SAMPLE_COUNT)
    orders = list(permutations(ARMS)) * 2
    random.Random(ORDER_SEED).shuffle(orders)
    groups = [(list(o), chosen[b * SIZE:(b + 1) * SIZE]) for b, o in enumerate(orders)]
    pilot_ids = chosen[-4:]
    return groups, pilot_ids


def _digest_map(plan_doc: dict) -> dict[int, str]:
    out: dict[int, str] = {}
    for blk in plan_doc["blocks"]:
        for item in blk["items"]:
            out[int(item["index"])] = item["prompt_sha256"]
    for item in plan_doc["pilot"]["items"]:
        out[int(item["index"])] = item["prompt_sha256"]
    return out


def make_plan(dataset):
    if len(dataset) != TRAIN_LEN:
        raise ValueError(f"expected GSM8K main train of length {TRAIN_LEN}")
    cal_pilot = numeric.serving_pilot()[2]
    seen = set(cal_pilot["prompt_sha256"])
    entry_plan = bench_entry.read_plan()
    replay_plan = bench_entry_replay.read_plan()
    for prior_plan in (entry_plan, replay_plan):
        seen.update(_digest_map(prior_plan).values())

    excl = excluded()
    actual_excl_hashes = {
        numeric.digest((dataset[idx]["question"] + numeric.SUFFIX).encode())
        for idx in excl
    }
    if not actual_excl_hashes.issubset(seen):
        raise ValueError("missing excluded prompt hash in prior plans")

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
    if len(set(pilot_ids)) != 4:
        raise ValueError("pilot items must be distinct")
    return dict(
        dataset="GSM8K main train",
        dataset_length=TRAIN_LEN,
        primary=PRIMARY,
        item_seed=ITEM_SEED,
        order_seed=ORDER_SEED,
        max_tokens=numeric.CAP,
        limit=physical.LIMIT,
        profile=hooks.ARM,
        source_plans={
            "bench_entry": bench_entry.FROZEN,
            "bench_entry_replay": bench_entry_replay.FROZEN,
        },
        table_sha256=ranked.source.read_plan()["training"]["table_sha256"],
        secondary=(
            "Paired group bootstrap, traffic split, task rate, exact route and response agreement, "
            "order, TTFT, split 1-2 vs 3-18, and swap sensitivity (1024 MB)."
        ),
        blocks=[dict(order=order, items=[item(i) for i in ids]) for order, ids in groups],
        pilot=dict(order=["startup", "plain", "forecast"], items=[item(i) for i in pilot_ids]),
    )


def read_plan(path=PLAN, *, pilot=False):
    raw = Path(path).read_bytes()
    digest = numeric.digest(raw)
    if digest != FROZEN:
        raise ValueError("unexpected startup replacement protocol")
    doc = json.loads(raw)
    seq, pilot_ids = design()
    expected_sources = {
        "bench_entry": bench_entry.FROZEN,
        "bench_entry_replay": bench_entry_replay.FROZEN,
    }
    if ([(b["order"], [x["index"] for x in b["items"]]) for b in doc["blocks"]] != seq
            or [x["index"] for x in doc["pilot"]["items"]] != pilot_ids
            or doc["pilot"]["order"] != ["startup", "plain", "forecast"]
            or doc["dataset"] != "GSM8K main train"
            or doc["source_plans"] != expected_sources
            or doc["table_sha256"] != ranked.source.read_plan()["training"]["table_sha256"]
            or doc["primary"] != PRIMARY
            or doc["profile"] != hooks.ARM
            or doc["limit"] != physical.LIMIT
            or doc["max_tokens"] != numeric.CAP
            or doc["dataset_length"] != TRAIN_LEN):
        raise ValueError("changed startup replacement study")
    return dict(doc, blocks=[doc["pilot"]]) if pilot else doc


def controls(plan, pilot, model=None):
    manifest, payload = ranked.controls(plan, pilot, model)
    manifest.update(
        modes=list(ARMS),
        frozen=FROZEN,
        evidence="Startup-window private replacement policy on GSM8K main train.",
    )
    sha_map = dict(manifest["sha256"])
    for src in (
        Path(__file__),
        Path(startup_runtime.__file__),
        Path(bench_entry.__file__),
        Path(bench_entry_replay.__file__),
    ):
        sha_map[src.name] = numeric.digest(src.read_bytes())
    manifest["sha256"] = sha_map
    return manifest, payload


def attach(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.deepseek_v41.moe_offload import _ExpertSlots
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if (mode not in ARMS or not rt.uniform
            or rt.limits != (hooks.trial.UNIFORM_DELTA,) * hooks.cap.LAYERS):
        raise RuntimeError("expected the frozen uniform-recovery profile")
    folder_path = Path(folder)
    cycle_stream = (folder_path / "cycles.bin").open("xb", buffering=0)
    rule_stream = (folder_path / "rules.bin").open("xb", buffering=0)

    def record(*values):
        if cycle_stream.write(CYCLE.pack(*values)) != CYCLE.size:
            raise OSError("incomplete cycle record")

    def on_rule(active_rule: str):
        if active_rule == "forecast":
            byte = b"F"
        elif active_rule == "plain":
            byte = b"P"
        else:
            raise ValueError(f"unexpected active rule: {active_rule}")
        if rule_stream.write(byte) != 1:
            raise OSError("incomplete rule record")

    adapter = startup_runtime.StartupAdapter(
        rt,
        bg,
        mx,
        _ExpertSlots,
        limits=(physical.LIMIT,) * hooks.cap.LAYERS,
        rule=mode,
        table=ranked.source.read_plan()["table"],
        blocks=numeric.serving_pilot()[0],
        observe=record,
        on_rule=on_rule,
    )
    fixed_worker.start(adapter, folder)
    print(BANNER + mode, flush=True)
    return rt


def _validate_rule_bytes(raw_rules: bytes, expected_len: int, mode: str) -> str:
    if mode not in ARMS:
        raise ValueError(f"unknown arm mode: {mode}")
    if len(raw_rules) != expected_len:
        raise ValueError(f"rule record count mismatch: got {len(raw_rules)}, expected {expected_len}")
    text = raw_rules.decode("ascii")
    if set(text) - {"F", "P"}:
        raise ValueError("invalid byte in active rules stream")
    if mode == "forecast" and text != "F" * expected_len:
        raise ValueError("forecast arm did not execute F on every request")
    if mode == "plain" and text != "P" * expected_len:
        raise ValueError("plain arm did not execute P on every request")
    if mode == "startup":
        prefix_len = min(3, expected_len)
        expected = ("F" * prefix_len) + ("P" * max(0, expected_len - prefix_len))
        if text != expected:
            raise ValueError(f"startup arm rule mismatch: got {text}, expected {expected}")
    return text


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
            "from scripts.bench_startup import attach\n"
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
            bench.ModeExecutionPlan(mode, f"Startup timing group {block + 1}", None, env),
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
        raw = (folder / "cycles.bin").read_bytes()
        raw_rules = (folder / "rules.bin").read_bytes()
        proposals = fixed_worker.decode((folder / "proposals.bin").read_bytes(), len(prompts))
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    active_rules = _validate_rule_bytes(raw_rules, len(prompts), mode)
    cycles = ranked.decode(raw, [r["mtp_cycles"] for r in rows.values()])
    rows.pop("warmup")
    for row, info, log in zip(rows.values(), cycles[1:], proposals[1:]):
        if "text_preview" in row or "score" not in row or len(log) != 2 * row["mtp_cycles"]:
            raise RuntimeError("invalid score or verifier log")
        row.update(info, proposal_log=log)
    return dict(result, block=block, active_rules=active_rules)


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
        raise ValueError("wrong dataset or protocol")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir / spec.name if args.live else None)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    from scripts.summarize_startup import validate

    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an incomplete study")
    data = (
        json.loads(args.out.read_text())
        if args.resume
        else dict(manifest=manifest, runs=[], complete=False)
    )
    todo = physical.partition.counter.validate_progress(data, plan, manifest)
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
