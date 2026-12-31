#!/usr/bin/env python3
"""Independent post-prefill entry history replay diagnostic for LuckyRoute."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_entry as base, entry_replay_worker as worker

numeric, bench = base.numeric, base.bench
PLAN = ROOT / "artifacts/entry_replay_plan.json"
OUTPUT = ROOT / "benchmarks/results/entry_replay.json"
FROZEN = "ffcbad603661c3bacd2f7afaaa7fe407c76b14e4b54d7ae1499130d82b5e4b2a"
BLOCKS, SIZE = 4, 12
ITEM_SEED = 1279719
ARMS = worker.ARMS
CAP = numeric.CAP
PRIMARY = (
    "Descriptive count of identical complete fingerprints for capture vs replay_short "
    "contrasted with capture vs short, with replay vs capture as positive control; "
    "no p-values, no speed claims, and no causal identification beyond policy comparison."
)


def _excluded_indices_and_hashes(ds=None):
    _, _, pilot_meta = numeric.serving_pilot()
    excluded_idx = set(pilot_meta["indices"])
    excluded_hashes = set(pilot_meta.get("prompt_sha256", ()))
    base_seq, _, base_pilot_ids = base.design()
    for _, ids in base_seq:
        excluded_idx.update(ids)
    excluded_idx.update(base_pilot_ids)
    if ds is not None:
        base_plan = base.make_plan(ds)
        for block in base_plan.get("blocks", []):
            for item in block.get("items", []):
                excluded_idx.add(item["index"])
                excluded_hashes.add(item["prompt_sha256"])
        for item in base_plan.get("pilot", {}).get("items", []):
            excluded_idx.add(item["index"])
            excluded_hashes.add(item["prompt_sha256"])
    return excluded_idx, excluded_hashes


def design(excluded_extra=None):
    excluded, _ = _excluded_indices_and_hashes(None)
    if excluded_extra:
        excluded = set(excluded) | set(excluded_extra)
    pool = [i for i in range(7473) if i not in excluded]
    sample = random.Random(ITEM_SEED).sample(pool, BLOCKS * SIZE + 2)
    order = list(ARMS)
    blocks = [(order, sample[i * SIZE : (i + 1) * SIZE]) for i in range(BLOCKS)]
    return blocks, order, sample[-2:]


def make_plan(ds):
    if len(ds) != 7473:
        raise ValueError("expected GSM8K main train")
    excluded_indices, seen_hashes = _excluded_indices_and_hashes(ds)
    seen_indices = set()
    seq, pilot_order, pilot_ids = design(excluded_indices)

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
        "max_tokens": CAP,
        "profile": base.hooks.ARM,
        "group": 8,
        "draft_limit": [7, 1],
        "blocks": blocks,
        "pilot": pilot,
    }


def read_plan(path=PLAN, *, pilot=False):
    raw = path.read_bytes()
    if numeric.digest(raw) != FROZEN:
        raise ValueError("unexpected entry replay plan")
    plan = json.loads(raw)
    seq, pilot_order, pilot_ids = design()
    if (
        plan.get("dataset") != "GSM8K main train"
        or [(b["order"], [x["index"] for x in b["items"]]) for b in plan["blocks"]] != seq
        or plan["pilot"]["order"] != pilot_order
        or [x["index"] for x in plan["pilot"]["items"]] != pilot_ids
        or plan.get("primary") != PRIMARY
        or plan.get("profile") != base.hooks.ARM
        or plan.get("max_tokens") != CAP
    ):
        raise ValueError("changed design")
    return dict(plan, blocks=[plan["pilot"]]) if pilot else plan


def controls(plan, pilot, model=None):
    env, payload = base.controls(plan, pilot, model=model)
    env.update(
        dataset=plan["dataset"],
        max_tokens=CAP,
        modes=list(ARMS),
        pilot=pilot,
        frozen=FROZEN,
        evidence=(
            "Post-prefill entry history replay diagnostic with EntryAdapter(mode='entry'); "
            "no timing claims, no raw text or archive."
        ),
    )
    for p in (Path(__file__), Path(worker.__file__)):
        env["sha256"][p.name] = numeric.digest(p.read_bytes())
    return env, payload


def run(args):
    from datasets import Dataset
    from scripts.summarize_entry_replay import validate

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
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=base.hooks.trial.RESIDENT_FRACTION)
    manifest, payload = controls(plan, args.pilot, args.model_dir / spec.name)
    print(len(plan["blocks"]), "groups. Pilot", args.pilot, PRIMARY, flush=True)
    if not args.live:
        return
    if args.pilot and args.out.resolve() == OUTPUT.resolve():
        raise ValueError("use a separate --out for the pilot")
    if args.resume != args.out.exists():
        raise FileExistsError("use a new path or --resume for an unfinished study")
    data = (
        json.loads(args.out.read_text())
        if args.resume
        else {"manifest": manifest, "runs": [], "complete": False}
    )
    if data.get("manifest") != manifest:
        raise ValueError("manifest mismatch")
    if args.resume:
        validate(data, plan, pilot=args.pilot, partial=True)

    completed_blocks = {r["block"] for r in data["runs"] if r.get("mode") == ARMS[-1]}
    remaining_blocks = [b for b in range(len(plan["blocks"])) if b not in completed_blocks]
    if not remaining_blocks:
        raise ValueError("completed study")

    for block_idx in remaining_blocks[: args.max_blocks]:
        block_spec = plan["blocks"][block_idx]
        names = [str(it["index"]) for it in block_spec["items"]]
        prompts = [bench.DEFAULT_PROMPTS[0]]
        gold = {}
        for name in names:
            row = ds[int(name)]
            prompts.append(bench.BenchmarkPrompt(name, row["question"] + numeric.SUFFIX, CAP))
            gold[name] = row["answer"]

        captured_masks = None
        group_runs = []
        for mode in ARMS:
            masks_arg = captured_masks if mode in ("replay", "replay_short") else None
            run_dict, out_bytes = base.serve_entry(
                block_idx,
                mode,
                spec,
                args.model_dir,
                prompts,
                gold,
                payload,
                diagnostic=True,
                masks=masks_arg,
            )
            if mode == "capture":
                captured_masks = out_bytes
            group_runs.append(run_dict)

        data["runs"].extend(group_runs)
        data["complete"] = len(data["runs"]) == len(plan["blocks"]) * len(ARMS)
        encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
        try:
            validate(data, plan, pilot=args.pilot, partial=not data["complete"])
        except Exception:
            atomic_write_text(args.out.with_suffix(".unverified.json"), encoded)
            raise
        atomic_write_text(args.out, encoded)
        print("Recorded group", block_idx + 1, "runs", len(data["runs"]), flush=True)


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
