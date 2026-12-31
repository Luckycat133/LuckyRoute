#!/usr/bin/env python3
"""Paired greedy GSM8K runs. Only score the final marked numeric answer.

Each half is a separate quiet window. A completed arm is never silently
replaced. Partial runs may be resumed at a fresh server boundary.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_verification as trial
from scripts import bench_vnext_e2e as bench
from scripts.replay_verification import mass_threshold, THRESHOLDS
from scripts.score_numeric import grade, parse_gold

ARMS = ("uniform", "fixed_mass", "prefix", "uniform_recover", "fixed_token_mass", "unpenalized", "paid", "single", "mass", "fixed_uniform")
PILOT = ROOT / "artifacts" / "numeric_pilot.npz"
# The transfer study uses its original archive. The controlled serving
# studies refit on the same training questions from a private hot start.
SERVING_PILOT = ROOT / "artifacts" / "serving_probe.npz"
GUARD = "aggressive"
HALF = 64
CAP = 448
SUFFIX = ("\nShow a concise calculation. End with a final line containing exactly "
          "#### followed by a space and the numeric answer. No units or other text on that line.")
HOT_INIT = bench.safe_hot_init_k(trial.RESIDENT_FRACTION)


def indices():
    # Keep clear of the leading calibration and prior evaluation ranges.
    return random.Random(314159).sample(range(256, 1319), 2 * HALF)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pilot(path=PILOT):
    from scripts.calibrate_numeric import table_view, LAYERS, SIZE, MAX_WIDTH

    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["info"]))
        tokens, blocks, widths = data["tokens"], data["blocks"], data["widths"]
    if (meta["dataset"] != "GSM8K main train" or len(set(meta["prompt_sha256"])) != SIZE
            or meta["slots"] != trial.SLOTS or meta["model"] != "DeepSeek-V4.1"
            or meta["files"][trial.PROFILE.name] != digest(trial.PROFILE.read_bytes())
            or widths.shape != (MAX_WIDTH,)):
        raise ValueError("unexpected pilot configuration")
    table_view(np.concatenate([tokens, blocks, np.tile(widths, (LAYERS, 1))], axis=1))
    return blocks, tokens, meta


def serving_pilot(path=SERVING_PILOT):
    """Require the original training sample and a fixed, nonpersistent seed."""
    blocks, tokens, meta = read_pilot(path)
    prior = read_pilot()[2]
    sources = [ROOT/"scripts/calibrate_numeric.py", Path(bench.__file__)]
    if (any(meta.get(k) != prior[k] for k in ("dataset", "seed", "indices", "prompt_sha256", "cap"))
            or meta.get("hot_start_sha256") != digest(bench.hot_start_payload())
            or meta.get("hot_init") != HOT_INIT or meta.get("guard_tier") != GUARD
            or any(meta["files"].get(p.name) != digest(p.read_bytes()) for p in sources)):
        raise ValueError("unexpected calibration sample, seed, or collection program")
    return blocks, tokens, meta


def profiles(blocks=None, tokens=None):
    doc = json.loads(trial.PROFILE.read_text())
    arms = doc["profiles"]
    if arms != trial.variants(arms["prefix"]):
        raise ValueError("controlled comparison profiles have diverged")
    cfg = dict(arms["prefix"], deltas=[0.] * 40, rank0_scales=None,
               redundancy_alpha=0., max_gate_tv=mass_threshold())
    base = {k: arms[k] for k in ARMS if k in arms}
    base["mass"] = cfg
    base["uniform_recover"] = dict(cfg, reuse_uniform_delta=trial.UNIFORM_DELTA)
    del base["uniform_recover"]["max_gate_tv"]
    base["paid"] = dict(cfg, credit_paid=True)
    if blocks is not None:
        from luckyroute.placement_transfer import rank_mask
        mask = rank_mask(blocks, cfg["caps_050"])
        residents = [np.flatnonzero(row).tolist() for row in mask]
        for name in ("uniform", "mass"):
            base["fixed_" + name] = dict(base[name], logical_residents=residents)
        if tokens is not None:
            token_mask = rank_mask(tokens, cfg["caps_050"])
            token_ids = [np.flatnonzero(row).tolist() for row in token_mask]
            base["fixed_token_mass"] = dict(cfg, logical_residents=token_ids)
    doc["profiles"] = base
    return doc


def make_split(ds, phase):
    if len(ds) != 1319 or phase not in (0, 1):
        raise ValueError("expected the GSM8K main test split and phase zero or one")
    prompts, gold, items = [bench.DEFAULT_PROMPTS[0]], {}, []
    for i in indices()[phase * HALF:(phase + 1) * HALF]:
        row = ds[i]
        p = bench.BenchmarkPrompt(str(i), row["question"] + SUFFIX, CAP)
        prompts.append(p)
        gold[p.name] = row["answer"]
        items.append({"index": i, "prompt_sha256": digest(p.content.encode()),
                      "answer_sha256": digest(parse_gold(row["answer"]).encode())})
    if len({x["prompt_sha256"] for x in items}) != HALF:
        raise ValueError("duplicate question")
    return prompts, gold, items


def runtime_manifest(profile_bytes, model=None):
    """Fingerprint all evaluated policies. CPU planning needs no serving installation."""
    paths = [SERVING_PILOT, ROOT / "scripts/calibrate_numeric.py", Path(__file__), Path(bench.__file__),
             Path(trial.__file__), THRESHOLDS, trial.HEAD, trial.PROFILE,
             ROOT / "scripts/score_numeric.py", ROOT / "scripts/replay_verification.py"]
    paths += [ROOT / "luckyroute" / p for p in (
        "mass_guard.py", "paid_guard.py", "uniform_reuse.py", "mass_metal.py", "mass_runtime.py", "logical_routing.py", "placement_transfer.py", "_omlx_kernels.py", "_omlx_config.py",
        "_omlx_loader.py", "_omlx_runtime.py", "_omlx_clique.py", "metal_kernels.py", "_dynamic_metal.py")]
    info = {
        "evidence": "Live greedy generation, evolving individual caches, no policy mixing",
        "model": "DeepSeek-V4.1", "temperature": 0., "seed": 42,
        "hot_init": HOT_INIT, "guard_tier": GUARD, "resident_slots": trial.SLOTS,
        "hot_start_sha256": digest(bench.hot_start_payload()),
        "prefetch": "off", "profiles_sha256": digest(profile_bytes),
    }
    if model is not None:
        import omlx
        engine = Path(omlx.__file__).resolve().parent
        paths += [engine / "patches/deepseek_v41" / f for f in ("decode_moe.py", "moe_offload.py")]
        paths += [model / f for f in ("config.json", "tokenizer.json", "model.safetensors.index.json")]
        info.update(hardware=bench.collect_hardware_metadata(),
                    versions={name: version(name) for name in ("omlx", "mlx", "datasets")})
    info["sha256"] = {p.name: digest(p.read_bytes()) for p in paths}
    return info


def manifest(items, profile_bytes, phase, model):
    return dict(runtime_manifest(profile_bytes, model),
                dataset="GSM8K main test", phase=phase, items=items,
                order=list(ARMS if not phase else reversed(ARMS)), max_tokens=CAP)


def required_log_markers(arm):
    markers = [f"(sum={trial.SLOTS},", f"Memory guard tier: {GUARD} (guard on)"]
    if arm.startswith("fixed_"):
        markers.append("[LuckyRoute] frozen logical residents active")
    if arm == "uniform_recover":
        markers.append("[LuckyRoute] uniform reuse active on Metal")
    if arm == "paid":
        markers.append("[LuckyRoute] paid-prefix selection active")
    if arm.endswith("mass") or arm == "paid":
        markers.append("[LuckyRoute] gate TV ceiling active on Metal")
    return markers


def serve_arm(arm, description, profile_path, prompts, model_dir, score):
    """Shared by the task and repeatability studies, one isolated server per call."""
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=trial.RESIDENT_FRACTION)
    env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=arm,
               OMLX_V41_HOT_INIT_K=str(HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
               OMLX_HOTROUTE_REPO=str(ROOT), OMLX_HOTROUTE_PROFILES_JSON=str(profile_path),
               OMLX_HOTROUTE_HEAD2_WEIGHTS=str(trial.HEAD))
    mode = bench.ModeExecutionPlan(arm, description, None, env)
    result = bench.run_mode_live(
        spec, mode, prompts, sys.executable, str(model_dir), bench.DEFAULT_PORT,
        startup_timeout_s=300, verify_profile=True, score=score, required_log=required_log_markers(arm),
        guard_tier=GUARD)
    result["prompts"].pop("warmup")
    if result["hot_start_sha256"] != digest(bench.hot_start_payload()):
        raise RuntimeError("different expert initialization")
    for name in ("env_overrides", "omlx_repo"):
        result.pop(name)
    if (result["profile_verified"] is not True or result["mode"] != arm
            or list(result["prompts"]) != [p.name for p in prompts if p.measured]
            or any("score" not in r or "text_preview" in r for r in result["prompts"].values())):
        raise RuntimeError("invalid scored responses or profile confirmation")
    return result


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import Dataset, load_dataset
    ds = (Dataset.from_file(str(args.arrow)) if args.arrow else
          load_dataset("openai/gsm8k", "main", split="test"))
    prompts, gold, items = make_split(ds, args.phase)
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=trial.RESIDENT_FRACTION)
    blocks, tokens, pilot = serving_pilot()
    if set(pilot["prompt_sha256"]).intersection(p["prompt_sha256"] for p in items):
        raise ValueError("test prompts overlap the calibration pilot")
    profile_bytes = (json.dumps(profiles(blocks, tokens), indent=2, allow_nan=False) + "\n").encode()
    plan = manifest(items, profile_bytes, args.phase, args.model_dir / spec.name)
    print(f"Phase {args.phase}, {len(items)} questions, cap {CAP}, order {plan['order']}")
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() != args.resume:
        raise FileExistsError("use a fresh path, or --resume for a matching unfinished phase")
    data = (json.loads(args.out.read_text()) if args.resume
            else {"manifest": plan, "runs": [], "complete": False})
    done = [r["mode"] for r in data["runs"]]
    if (data["manifest"] != plan or data["complete"] or done != plan["order"][:len(done)]
            or not all(r["profile_verified"] is True and list(r["prompts"]) == list(gold)
                       and all("score" in p for p in r["prompts"].values()) for r in data["runs"])):
        raise ValueError("completed, incompatible or invalid results")

    def score(p, text, finish):
        return grade(text, gold[p.name], finish)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "profiles.json"
        path.write_bytes(profile_bytes)
        for arm in plan["order"][len(done):len(done) + args.max_arms]:
            result = serve_arm(arm, "GSM8K", path, prompts, args.model_dir, score)
            data["runs"].append(result)
            data["complete"] = len(data["runs"]) == len(ARMS)
            atomic_write_text(args.out, json.dumps(data, indent=2, allow_nan=False) + "\n")
            print("Recorded", arm, sum(p["score"]["correct"] for p in result["prompts"].values()),
                  "correct,", sum(p["score"]["truncated"] for p in result["prompts"].values()), "truncated")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", type=int, required=True, choices=[0, 1])
    ap.add_argument("--arrow", type=Path, help="Cached main test Arrow file")
    ap.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-arms", type=int, default=len(ARMS), choices=range(1, len(ARMS)+1),
                    help="Stop cleanly at a server boundary. Continue the same phase with --resume.")
    args = ap.parse_args()
    if args.out is None:
        args.out = ROOT / f"benchmarks/results/numeric_half_{args.phase}.json"
    run(args)
