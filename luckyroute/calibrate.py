"""One-click end-to-end calibration pipeline for any local MLX/oMLX MoE model.

Runs:
  1. Collect trajectories (skips if dataset already exists and --recollect is False)
  2. Train Head 2 hybrid multi-horizon (m=1, 2) lookahead predictors + 32-dim expert embeddings
  3. Solve depth-calibrated & sensitivity-allocated Head 1 profiles
  4. Export self-contained portable sidecar bundle (`hotroute_head2.safetensors` + `profiles.json`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

from .collect import collect_deepseek_v41_trajectories, discover_corpus_files
from .prefetch_head import train_head2_suite
from .solve_profiles import build_optimal_profiles


def run_calibrate_pipeline(
    model_dir: str,
    corpus_roots: Sequence[Path],
    data_dir: Path,
    out_dir: Path,
    hot_file: Path,
    resident_fraction: float = 0.48,
    n_train: int = 10240,
    n_val: int = 2048,
    rank: int = 32,
    epochs: int = 18,
    recollect: bool = False,
) -> Path:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Collect trajectories if missing or forced
    if recollect or not (data_dir / "meta.json").exists():
        files = discover_corpus_files(corpus_roots, max_files=40)
        if not files:
            raise FileNotFoundError(f"No source/doc files found under {corpus_roots}")
        split = max(1, int(len(files) * 0.8))
        print(f"[Calibrate 1/3] Collecting trajectories from {len(files)} files into {data_dir}...", flush=True)
        collect_deepseek_v41_trajectories(
            model_dir=model_dir,
            out_dir=data_dir,
            train_files=files[:split],
            val_files=files[split:],
            n_train_tokens=n_train,
            n_val_tokens=n_val,
            resident_fraction=resident_fraction,
            hot_experts_file=hot_file if hot_file.exists() else None,
        )
    else:
        print(f"[Calibrate 1/3] Reusing existing trajectory dataset at {data_dir}", flush=True)

    # Stage 2: Train Head 2 + functional expert embeddings
    print(f"[Calibrate 2/3] Training Head 2 (rank={rank}, epochs={epochs}, horizons=(1, 2))...", flush=True)
    train_head2_suite(data_dir=data_dir, out_dir=out_dir, horizons=(1, 2), rank=rank, epochs=epochs)

    # Stage 3: Solve calibrated Head 1 profiles
    profiles_path = out_dir / "deepseek_v41_profiles_v2.json"
    print(f"[Calibrate 3/3] Solving 40-layer calibrated profiles -> {profiles_path}...", flush=True)
    build_optimal_profiles(data_dir=data_dir, out_path=profiles_path)

    print(
        f"\n[Calibrate] Bundle ready in {time.perf_counter() - t0:.1f}s:\n"
        f"  Weights : {out_dir / 'hotroute_head2.safetensors'}\n"
        f"  Profiles: {profiles_path}\n"
        f"  Activate: OMLX_HOTROUTE_PROFILE=taper_bal_red OMLX_V41_PREFETCH_DEPTH=2 omlx serve ...",
        flush=True,
    )
    return profiles_path
