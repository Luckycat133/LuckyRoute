#!/usr/bin/env python3
"""Repeat a greedy prompt suite with frozen and evolving routing masks.

One fresh server per arm and round. Reverse arm order in round two while
keeping prompt order and caps fixed. The default check needs no model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_numeric as numeric, bench_verification as trial, bench_vnext_e2e as bench

MODES = ("uniform", "fixed_uniform", "single", "prefix", "unpenalized", "paid",
         "mass", "uniform_recover", "full", "fixed_mass", "fixed_token_mass")
SCHEDULE = [(i, arm) for i, order in enumerate((MODES, reversed(MODES)), 1) for arm in order]
DEFAULT_OUT = ROOT / "benchmarks/results/routing_state.json"


def score_visible_content(prompt, text, finish):
    """The client separately records a digest of the stream including reasoning."""
    if finish not in ("stop", "length"):
        raise ValueError("unexpected finish status")
    return {"content_sha256": numeric.digest(text.encode()), "length": len(text), "finish": finish}


def build_plan(model=None):
    blocks, tokens, _ = numeric.serving_pilot()
    profiles = numeric.profiles(blocks, tokens)
    profiles["profiles"]["full"] = json.loads(trial.PROFILE.read_text())["profiles"]["full"]
    data = (json.dumps(profiles, indent=2, allow_nan=False) + "\n").encode()
    prompts = trial.prompt_set()
    items = [{"name": p.name, "prompt_sha256": numeric.digest(p.content.encode()),
              "max_tokens": p.max_tokens, "measured": p.measured} for p in prompts]
    manifest = dict(numeric.runtime_manifest(data, model), items=items, rounds=2,
                    dataset="Repeated prompt suite", order=[list(pair) for pair in SCHEDULE])
    manifest["sha256"][Path(__file__).name] = numeric.digest(Path(__file__).read_bytes())
    return manifest, prompts, data


def check_run(run, expected, prompts):
    measured = [p for p in prompts if p.measured]
    rows = run["prompts"]
    if ((run["round"], run["mode"]) != expected or list(rows) != [p.name for p in measured]
            or run["profile_verified"] is not True or run["guard_tier"] != numeric.GUARD):
        raise ValueError("incompatible run, prompt order or server profile")
    for p in measured:
        row = rows[p.name]
        score = row["score"]
        if (row["measured"] is not True or not 0 < row["completion_tokens"] <= p.max_tokens
                or score["finish"] not in ("stop", "length") or score["length"] < 0
                or len(score["content_sha256"]) != 64 or len(row["text_sha16"]) != 16):
            raise ValueError("incomplete scored response")


def run(args):
    if args.live and os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    model = args.model_dir / bench.DEFAULT_MODEL_SPECS[0].name if args.live else None
    manifest, prompts, data = build_plan(model)
    if not args.live:
        print(f"Checked {len(SCHEDULE)} runs, {sum(p.measured for p in prompts)} prompts per run.")
        return
    if args.out.exists() != args.resume:
        raise FileExistsError("use --resume only with an existing unfinished report")
    study = (json.loads(args.out.read_text()) if args.resume else
             {"manifest": manifest, "runs": [], "complete": False})
    n = len(study["runs"])
    if study["manifest"] != manifest or study["complete"] is not False or n >= len(SCHEDULE):
        raise ValueError("completed or incompatible study")
    for record, expected in zip(study["runs"], SCHEDULE):
        check_run(record, expected, prompts)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(data)
        for r, arm in SCHEDULE[n:n + args.max_arms]:
            result = numeric.serve_arm(arm, "Routing state", path, prompts, args.model_dir, score_visible_content)
            result["round"] = r
            check_run(result, (r, arm), prompts)
            study["runs"].append(result)
            study["complete"] = len(study["runs"]) == len(SCHEDULE)
            atomic_write_text(args.out, json.dumps(study, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-arms", type=int, default=len(SCHEDULE), choices=range(1, len(SCHEDULE)+1))
    run(ap.parse_args())
