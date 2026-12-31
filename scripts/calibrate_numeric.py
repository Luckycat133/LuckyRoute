#!/usr/bin/env python3
"""Count actual batched verifier selections on a disjoint GSM8K train pilot.

The observer synchronizes the GPU. Timings from this server are excluded.
Only per-layer aggregate counts leave the isolated benchmark directory.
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
from scripts import bench_numeric as numeric
from scripts import bench_verification as trial
from scripts import bench_vnext_e2e as bench

PILOT = numeric.PILOT
SIZE, CAP = 24, 256
LAYERS, EXPERTS, TOP_K, MAX_WIDTH = 40, 384, 6, 16
BANNER = "[LuckyRoute] isolated verification counter active"
GUARD = numeric.GUARD


def record(counts, lid, ids):
    """One invocation of the ordered score hook. Skip prefill before any sync."""
    if not 0 <= lid < LAYERS or ids.ndim != 2 or ids.shape[1] != TOP_K:
        raise ValueError("unexpected router geometry")
    width = ids.shape[0]
    if width > MAX_WIDTH or width == 0:
        return
    batch = np.asarray(ids)
    if (batch.dtype.kind not in "iu" or batch.min() < 0 or batch.max() >= EXPERTS
            or (np.diff(np.sort(batch, axis=1), axis=1) == 0).any()):
        raise ValueError("invalid expert selection")
    freq = np.bincount(batch.astype(np.intp, copy=False).ravel(), minlength=EXPERTS)
    layer = counts[lid]
    layer[:EXPERTS] += freq
    layer[EXPERTS:2*EXPERTS] += freq > 0
    layer[2*EXPERTS + width - 1] += 1


def instrument(path, *args, **kwargs):
    """Used by the temporary benchmark adapter only. Delegate all decisions."""
    from luckyroute.omlx_plugin import load_profile_runtime
    rt = load_profile_runtime(*args, **kwargs)
    if any(rt.deltas) or rt.cfg.batch_union or not rt.cfg.rank0_scales:
        raise ValueError("the pilot must use the unpenalized score hook")
    route = rt.route_speculative_batch_union
    table = np.load(path, mmap_mode="r+")

    def counted(lid, *values, **opts):
        idx, weights = route(lid, *values, **opts)
        record(table, lid, idx)
        return idx, weights

    rt.route_speculative_batch_union = counted
    print(BANNER, flush=True)
    return rt


def table_view(table):
    if (table.shape != (LAYERS, 2*EXPERTS + MAX_WIDTH)
            or table.dtype != np.int64 or table.min() < 0):
        raise ValueError("unexpected pilot table")
    tokens, blocks, widths = np.split(table, [EXPERTS, 2*EXPERTS], axis=1)
    if (not np.all(widths == widths[0]) or not widths[0, 1:].any()
            or not np.all(tokens.sum(axis=1) == TOP_K * (widths @ np.arange(1, MAX_WIDTH+1)))
            or np.any(tokens < blocks) or np.any(blocks > widths.sum(axis=1, keepdims=True))
            or np.any((tokens > 0) != (blocks > 0)) or np.any(tokens > MAX_WIDTH * blocks)):
        raise ValueError("unbalanced or incomplete pilot counters")
    return tokens, blocks, widths[0]


def adapter(temp):
    """Point the installed engine's legacy plugin import at an isolated observer."""
    table = temp / "counts.npy"
    np.save(table, np.zeros((LAYERS, 2*EXPERTS + MAX_WIDTH), dtype="<i8"))
    package = temp / "moe_hotroute"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "omlx_plugin.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from functools import partial\n"
        "from scripts.calibrate_numeric import instrument\n"
        f"load_profile_runtime = partial(instrument, {str(table)!r})\n")
    return table


def _completed(_prompt, _text, finish):
    return {"finished": finish in ("stop", "length")}


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import Dataset, load_dataset
    ds = (Dataset.from_file(str(args.arrow)) if args.arrow else
          load_dataset("openai/gsm8k", "main", split="train"))
    if len(ds) != 7473:
        raise ValueError("expected the GSM8K main training split")
    indices = random.Random(577).sample(range(len(ds)), SIZE)
    prompts = [bench.BenchmarkPrompt(str(i), ds[i]["question"] + numeric.SUFFIX, CAP) for i in indices]
    prompt_ids = [numeric.digest(p.content.encode()) for p in prompts]
    if len(set(prompt_ids)) != SIZE:
        raise ValueError("duplicate pilot prompt")
    if not args.live:
        print("Calibration plan", SIZE, "train prompts, cap", CAP)
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists():
        raise FileExistsError("use a fresh calibration output")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=trial.RESIDENT_FRACTION)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        table = adapter(path)
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off",
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(trial.PROFILE),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(trial.HEAD), OMLX_HOTROUTE_PROFILE="unpenalized")
        mode = bench.ModeExecutionPlan("unpenalized", "Diagnostic pilot", None, env)
        result = bench.run_mode_live(
            spec, mode, prompts, sys.executable, str(args.model_dir), bench.DEFAULT_PORT,
            startup_timeout_s=300, verify_profile=True, required_log=["(sum=7040,", BANNER],
            guard_tier=GUARD, score=_completed)
        rows = list(result["prompts"].values())
        if (len(rows) != SIZE or not result["profile_verified"]
                or any(not row["score"]["finished"] for row in rows)):
            raise ValueError("invalid pilot response")
        tokens, blocks, widths = table_view(np.load(table))
    local = [Path(__file__), trial.PROFILE, Path(bench.__file__), args.model_dir / spec.name / "config.json"]
    metadata = dict(
        hot_start_sha256=result["hot_start_sha256"],
        evidence="GPU live unpenalized gate instrumentation. Exclude timing and scores.",
        model="DeepSeek-V4.1", dataset="GSM8K main train", seed=577, indices=indices, cap=CAP,
        prompt_sha256=prompt_ids, files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in local},
        versions={k: version(k) for k in ("mlx", "omlx", "datasets")},
        completions=sum(row["completion_tokens"] for row in rows), guard_tier=GUARD,
        hot_init=numeric.HOT_INIT, swap_delta_mb=result["swap_delta_mb"], slots=trial.SLOTS,
        hook="Batched score hook, widths one to sixteen. No observation on the separate scalar bias hook.")
    with args.out.open("xb") as f:
        np.savez_compressed(f, tokens=tokens, blocks=blocks, widths=widths,
                            info=json.dumps(metadata, allow_nan=False, sort_keys=True))
    print("Pilot verified, width histogram", widths, "distinct block requests", int(blocks.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    ap.add_argument("--out", type=Path, default=PILOT)
    run(ap.parse_args())
