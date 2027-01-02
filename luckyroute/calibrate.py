"""One-click end-to-end calibration pipeline."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Sequence
from .collect import collect_deepseek_v41_trajectories, discover_corpus_files
from .prefetch_head import train_head2_suite
from .solve_profiles import build_optimal_profiles

def run_calibrate_pipeline(model_dir: str, corpus_roots: Sequence[Path], data_dir: Path, out_dir: Path, hot_file: Path, resident_fraction: float = 0.48, n_train: int = 10240, n_val: int = 2048, rank: int = 32, epochs: int = 18, recollect: bool = False) -> Path:
    t0 = time.perf_counter(); out_dir.mkdir(parents=True, exist_ok=True)
    if recollect or not (data_dir / "meta.json").exists():
        files = discover_corpus_files(corpus_roots, max_files=40)
        if not files: raise FileNotFoundError(f"No source/doc files found under {corpus_roots}")
        split = max(1, int(len(files) * 0.8))
        collect_deepseek_v41_trajectories(model_dir, data_dir, files[:split], files[split:], n_train, n_val, resident_fraction, hot_file if hot_file.exists() else None)
    train_head2_suite(data_dir=data_dir, out_dir=out_dir, horizons=(1, 2), rank=rank, epochs=epochs)
    profiles_path = out_dir / "deepseek_v41_profiles_v2.json"; build_optimal_profiles(data_dir=data_dir, out_path=profiles_path)
    print(f"[Calibrate] Ready in {time.perf_counter() - t0:.1f}s -> {profiles_path}", flush=True); return profiles_path
