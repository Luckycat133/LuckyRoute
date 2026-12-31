#!/usr/bin/env python3
"""Controlled verification-policy ablation, with one isolated oMLX process per arm.

The default invocation checks a cached calibration on the CPU. For full-model
serving, use scripts/quiet_gpu_runner.sh -- python3 scripts/bench_verification.py --live
and select a fresh output file. No production settings or profiles are edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from dataclasses import replace
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import bench_vnext_e2e as bench
from luckyroute._safety import atomic_write_text

PROFILE = ROOT / "artifacts" / "verification_policy.json"
GRID = ROOT / "artifacts" / "verification_grid.npz"
HEAD = ROOT / "artifacts" / "hotroute_head2.safetensors"
ARMS = ("unpenalized", "uniform", "single", "prefix", "full")
# Chosen before the live experiment using calibration cold unions at width 8.
UNIFORM_DELTA = 0.41
SLOTS = 7040
RESIDENT_FRACTION = SLOTS / (40 * 384)


def prompt_set():
    more = (
        bench.BenchmarkPrompt("search", "Return Python code only. Implement Dijkstra with a heap, "
                              "returning a path as well as its length. Add two tests.", 224),
        bench.BenchmarkPrompt("math", "How many 8-digit numbers contain exactly three copies "
                              "of the digit 2? Explain the leading-zero correction.", 192),
        bench.BenchmarkPrompt("switch", "用中文说明归并排序的复杂度，给出一个稳定的 Python 实现和两个边界测试。", 224),
        bench.BenchmarkPrompt("review", "A server caches blocks in a Python list ordered by recency. "
                              "Every hit calls remove(key) then append(key). Review its complexity, "
                              "give a counterexample and suggest a constant-time fix.", 192),
        bench.BenchmarkPrompt("sql", "Given visits(user_id, day, device), write a SQL query returning "
                              "the longest consecutive streak of active days per user. Explain how "
                              "you handle repeated visits from different devices.", 224),
    )
    return (*bench.DEFAULT_PROMPTS[:-2], *more)


def variants(policy):
    caps = policy["caps_050"]
    if (len(caps) != 40 or any(type(c) is not int or not 112 <= c <= 384 or c % 8 for c in caps)
            or sum(caps) != SLOTS):
        raise ValueError("expected 40 on-grid capacities totaling 7040 for this experiment")
    if (policy.get("mode") != "calibrated" or policy.get("caps") is not None
            or any(policy.get(opt) for opt in ("zero_shot_online", "elastic_k", "rank_scales",
                                              "entropy_gate", "clique_prefetch"))
            or len(policy["deltas"]) != 40 or not any(policy["deltas"])
            or any(not math.isfinite(d) or d < 0 for d in policy["deltas"])
            or policy.get("rank0_scales") != [0.5] * 12 + [0.75] * 12 + [1.] * 16
            or policy.get("redundancy_alpha") != .3):
        raise ValueError("a calibrated schedule is required")
    out = {}
    for arm in ARMS:
        # Unit position multipliers also hold singleton handling fixed across arms.
        cfg = dict(policy, caps_resident_fraction=RESIDENT_FRACTION,
                   batch_union=arm in ("prefix", "full"),
                   causal_batch_union=arm == "prefix",
                   spec_anchor_scale=1.0, spec_pos_slope=0.0,
                   layer_aware_spec_slope=False, adaptive_shift_boost=False)
        if arm == "unpenalized":
            cfg["deltas"] = [0.0] * 40
        if arm == "uniform":
            cfg.update(deltas=[UNIFORM_DELTA] * 40, rank0_scales=[1.0] * 40, redundancy_alpha=0.0)
        out[arm] = cfg
    return out


def frozen_profile():
    """Resolve the exact recorded cost grid without private text or activations."""
    import numpy as np
    from luckyroute.joint_allocator import solve_generic_joint_allocation

    tables = [[] for _ in range(40)]
    with np.load(GRID, allow_pickle=False) as grid:
        for layer, cap, delta, miss, kl in grid["rows"]:
            tables[int(layer)].append((int(cap), float(delta), float(miss), float(kl)))
        caps, deltas = solve_generic_joint_allocation(
            tables, SLOTS, float(grid["lam"]), grid["priorities"].tolist(), (112, 384))
    return dict(mode="calibrated", deltas=[round(min(2.8, d / .895), 3) for d in deltas],
                redundancy_alpha=.3, use_head2=True, head2_max_src_layer=None,
                batch_union=True, spec_anchor_scale=1., spec_pos_slope=0.,
                rank0_scales=[.5] * 12 + [.75] * 12 + [1.] * 16, caps_050=caps)


def fit_traces(export_grid=None):
    from luckyroute.joint_allocator import PROFILES_PATH, register_luckyroute_v3_profiles

    with tempfile.TemporaryDirectory() as tmp:
        profiles = Path(tmp) / "profiles.json"
        profiles.write_bytes(PROFILES_PATH.read_bytes())
        register_luckyroute_v3_profiles(profiles, total_slots=SLOTS, use_live_feedback=False, export_grid=export_grid)
        return json.loads(profiles.read_text())["profiles"]["lucky_pareto_v3"]


def run(args):
    if args.calibrate or args.fit_traces:
        if args.fit_traces and args.profile.resolve() == PROFILE.resolve():
            raise ValueError("use --profile with a separate path to preserve the frozen experiment")
        balanced = fit_traces(args.export_grid) if args.fit_traces else frozen_profile()
        doc = {"model": "DeepSeek-V4.1", "n_layers": 40, "profiles": variants(balanced)}
        atomic_write_text(args.profile, json.dumps(doc, indent=2) + "\n")
    doc = json.loads(args.profile.read_text())
    arms = variants(doc["profiles"]["prefix"])
    if arms != doc["profiles"]:
        raise ValueError("policy variants have diverged")
    prompts = prompt_set()
    if not args.live:
        print(f"Validated {len(arms)} arms, {sum(p.measured for p in prompts)} measured prompts, "
              "one capacity vector. No model loaded.")
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Launch --live via scripts/quiet_gpu_runner.sh")
    if args.out.exists():
        raise FileExistsError(f"Refusing to mix runs in {args.out}")
    if not HEAD.is_file() or args.rounds < 1 or len(set(args.arms)) != len(args.arms):
        raise ValueError("Missing predictor, invalid round count or duplicate arm")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=RESIDENT_FRACTION)
    common = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off",
                  OMLX_V41_HOT_INIT_K=str(bench.safe_hot_init_k(RESIDENT_FRACTION)),
                  OMLX_V41_HOT_INIT_ASYNC="0", OMLX_HOTROUTE_REPO=str(ROOT),
                  OMLX_HOTROUTE_PROFILES_JSON=str(args.profile.resolve()),
                  OMLX_HOTROUTE_HEAD2_WEIGHTS=str(HEAD))
    files = [args.profile, HEAD, Path(__file__), Path(bench.__file__), GRID]
    files.extend(ROOT / "luckyroute" / name for name in ("metal_kernels.py", "_omlx_config.py",
                 "_omlx_kernels.py", "_omlx_loader.py", "_omlx_runtime.py", "_omlx_clique.py",
                 "_omlx_bridge.py", "_dynamic_metal.py", "omlx_plugin.py"))
    engine = Path(subprocess.check_output([args.python_bin, "-c",
        "from importlib.util import find_spec; print(find_spec('omlx').origin)"], text=True).strip()).parent
    files.extend(engine / "patches" / "deepseek_v41" / name for name in ("decode_moe.py", "moe_offload.py"))
    files.extend(engine.rglob("_v41_tune.py"))
    versions = subprocess.check_output([args.python_bin, "-c",
        "from importlib.metadata import version; import json; "
        "print(json.dumps({k: version(k) for k in ('omlx','mlx','mlx-lm')}))"], text=True)
    manifest = {
        "engine_versions": json.loads(versions),
        "started": datetime.now(timezone.utc).isoformat(), "model": "DeepSeek-V4.1",
        "resident_fraction": spec.resident_fraction, "resident_slots": SLOTS, "guard_tier": "aggressive",
        "hardware": bench.collect_hardware_metadata(),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "common_env": {k: v for k, v in common.items() if not k.startswith("OMLX_HOTROUTE_")},
        "prompt_sha256": {p.name: hashlib.sha256(p.content.encode()).hexdigest() for p in prompts},
        "max_tokens": {p.name: p.max_tokens for p in prompts}, "temperature": 0.0, "seed": 42,
        "rounds": args.rounds, "arms": args.arms,
    }
    report = {"manifest": manifest, "runs": []}
    for i in range(args.rounds):
        for arm in (args.arms if i % 2 == 0 else reversed(args.arms)):
            env = dict(common, OMLX_HOTROUTE_PROFILE=arm)
            plan = bench.ModeExecutionPlan(arm, "Controlled verification", None, env)
            data = bench.run_mode_live(spec, plan, prompts, args.python_bin, args.model_dir,
                                       bench.DEFAULT_PORT, startup_timeout_s=300, verify_profile=True,
                                       required_log=[f"(sum={SLOTS},", "Memory guard tier: aggressive (guard on)"],
                                       guard_tier="aggressive")
            if not data["profile_verified"]:
                raise RuntimeError("No verified router activation")
            for row in data["prompts"].values():
                row.pop("text_preview", None)
            for key in ("env_overrides", "omlx_repo"):
                data.pop(key)
            data["round"] = i + 1
            report["runs"].append(data)
            atomic_write_text(args.out, json.dumps(report, indent=2) + "\n")
            print("swap change (MiB)", data["swap_delta_mb"], "summary", data["summary"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--calibrate", action="store_true", help="Rebuild from the archived cost grid")
    group.add_argument("--fit-traces", action="store_true", help="Fit new tables from LUCKYROUTE_DATA_DIR")
    ap.add_argument("--export-grid", type=Path, help="New NPZ file for --fit-traces aggregate costs")
    ap.add_argument("--profile", type=Path, default=PROFILE)
    ap.add_argument("--out", type=Path, default=bench.DEFAULT_OUT_DIR / "verification_live.json")
    ap.add_argument("--model-dir", default=bench.DEFAULT_MODEL_DIR)
    ap.add_argument("--python-bin", default=bench.DEFAULT_PYTHON_BIN)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--live", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
