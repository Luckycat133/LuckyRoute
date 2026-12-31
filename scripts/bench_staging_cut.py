#!/usr/bin/env python3
"""Synthetic CPU calibration benchmark for staging_utility solvers."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import luckyroute.staging_utility as su  # noqa: E402

SEED = 20261231
SHAPE = (64, 39, 46)
SLICES = (4, 8, 12, 16, 32, 64)
BENEFIT = 50
COST = 3
REPS = 6


def _build_synthetic_family(seed: int = SEED) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_spans, n_stages, n_opts = SHAPE
    ret_inc = rng.poisson(0.35, size=(n_spans, n_stages, n_opts - 1)).astype(np.int64)
    err_inc = rng.poisson(0.18, size=(n_spans, n_stages, n_opts - 1)).astype(np.int64)
    retained = np.zeros(SHAPE, dtype=np.int64)
    errors = np.zeros(SHAPE, dtype=np.int64)
    retained[:, :, 1:] = np.cumsum(ret_inc[:, :, ::-1], axis=2)[:, :, ::-1]
    errors[:, :, 1:] = np.cumsum(err_inc[:, :, ::-1], axis=2)[:, :, ::-1]
    calls = np.full(SHAPE, 64, dtype=np.int64)
    calls[:, :, 0] = 0
    full_waste = rng.integers(140, 300, size=n_spans, dtype=np.int64)
    return retained, errors, calls, full_waste


def _median_ms(values: List[float]) -> float:
    return float(statistics.median(values))


def _run_benchmark(reps: int = REPS, benefit: int = BENEFIT, cost: int = COST) -> Dict[str, Any]:
    retained, errors, calls, full_waste = _build_synthetic_family(SEED)
    results: Dict[str, Any] = {}
    for s in SLICES:
        tables = (retained[:s], errors[:s], calls[:s], full_waste[:s])
        warm_nested = su.choose_nested(*tables, benefit=benefit, cost=cost)
        warm_choices = np.asarray(warm_nested, dtype=np.int64)
        nested_ms: List[float] = []
        choose_ms: List[float] = []
        choose_choices: List[int] | None = None
        if s <= 12:
            warm_choose = su.choose(*tables, benefit=benefit, cost=cost)
            warm_choose_arr = np.asarray(warm_choose, dtype=np.int64)
            if not np.array_equal(warm_choices, warm_choose_arr):
                raise AssertionError(f"Warm mismatch at S={s}")
            choose_choices = warm_choose_arr.tolist()
            for rep in range(reps):
                if rep % 2 == 0:
                    t0 = time.perf_counter_ns()
                    out_n = su.choose_nested(*tables, benefit=benefit, cost=cost)
                    t1 = time.perf_counter_ns()
                    t2 = time.perf_counter_ns()
                    out_c = su.choose(*tables, benefit=benefit, cost=cost)
                    t3 = time.perf_counter_ns()
                else:
                    t2 = time.perf_counter_ns()
                    out_c = su.choose(*tables, benefit=benefit, cost=cost)
                    t3 = time.perf_counter_ns()
                    t0 = time.perf_counter_ns()
                    out_n = su.choose_nested(*tables, benefit=benefit, cost=cost)
                    t1 = time.perf_counter_ns()
                arr_n = np.asarray(out_n, dtype=np.int64)
                arr_c = np.asarray(out_c, dtype=np.int64)
                if not (np.array_equal(arr_n, warm_choices) and np.array_equal(arr_c, warm_choices)):
                    raise AssertionError(f"Rep {rep} choice mismatch at S={s}")
                nested_ms.append((t1 - t0) / 1e6)
                choose_ms.append((t3 - t2) / 1e6)
        else:
            for rep in range(reps):
                t0 = time.perf_counter_ns()
                out_n = su.choose_nested(*tables, benefit=benefit, cost=cost)
                t1 = time.perf_counter_ns()
                if not np.array_equal(np.asarray(out_n, dtype=np.int64), warm_choices):
                    raise AssertionError(f"Rep {rep} nested mismatch at S={s}")
                nested_ms.append((t1 - t0) / 1e6)
        choices_list = warm_choices.tolist()
        cert_val = int(su.certified_value(*tables, choices=choices_list, benefit=benefit, cost=cost))
        entry: Dict[str, Any] = {
            "choose_nested": {"ms": nested_ms, "median_ms": _median_ms(nested_ms), "choices": choices_list},
            "certified_value": cert_val,
        }
        if s <= 12:
            entry["choose"] = {"ms": choose_ms, "median_ms": _median_ms(choose_ms), "choices": choose_choices}
        results[str(s)] = entry
    return {
        "scope": "synthetic_cpu_calibration_only",
        "seed": SEED, "shape": list(SHAPE),
        "costs": {"benefit": benefit, "cost": cost, "unit": "hundredths"},
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "reps": reps,
        "slices": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic CPU calibration timing for staging_utility.")
    parser.add_argument("--reps", type=int, default=REPS)
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be positive")
    payload = _run_benchmark(reps=args.reps)
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
