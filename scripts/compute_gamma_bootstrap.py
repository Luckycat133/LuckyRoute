#!/usr/bin/env python3
"""Compute OLS gamma_hat, 1000-resample bootstrap 95% CI, and LOO diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def compute_ols_power_law(s: np.ndarray, kl: np.ndarray) -> dict[str, float]:
    """Fit log(kl) = log(a) + gamma * log(s) via OLS and compute R^2 in KL space."""
    log_s = np.log(s)
    log_kl = np.log(kl)
    gamma_hat, log_a_hat = np.polyfit(log_s, log_kl, 1)
    a_hat = math.exp(float(log_a_hat))

    pred_kl = a_hat * (s ** float(gamma_hat))
    ss_res = float(np.sum((kl - pred_kl) ** 2))
    ss_tot = float(np.sum((kl - float(np.mean(kl))) ** 2))
    r2_kl = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    pred_log_kl = float(log_a_hat) + float(gamma_hat) * log_s
    ss_res_log = float(np.sum((log_kl - pred_log_kl) ** 2))
    ss_tot_log = float(np.sum((log_kl - float(np.mean(log_kl))) ** 2))
    r2_log = 1.0 - (ss_res_log / ss_tot_log) if ss_tot_log > 0.0 else 0.0

    return {
        "gamma_hat": float(gamma_hat),
        "a_hat": float(a_hat),
        "log_a_hat": float(log_a_hat),
        "r2_kl": float(r2_kl),
        "r2_log": float(r2_log),
    }


def extract_points(report: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    quality = report["quality"]
    exact_miss = float(quality["exact"]["cold_miss_rate"])
    deltas = ["uniform_d020", "uniform_d040", "uniform_d070"]
    s_vals = [exact_miss - float(quality[k]["cold_miss_rate"]) for k in deltas]
    kl_vals = [float(quality[k]["kl_mean"]) for k in deltas]
    return deltas, np.asarray(s_vals, dtype=np.float64), np.asarray(kl_vals, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap gamma exponent from pareto_report.json")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("artifacts/pareto_report.json"),
        help="Path to pareto_report.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results/gamma_bootstrap_ci.json"),
        help="Output JSON path",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="Number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    labels, s_arr, kl_arr = extract_points(report)
    fit = compute_ols_power_law(s_arr, kl_arr)

    rng = np.random.default_rng(args.seed)
    n = len(s_arr)
    boot_gammas: list[float] = []
    boot_a: list[float] = []

    for _ in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        s_b = s_arr[idx]
        kl_b = kl_arr[idx]
        if np.unique(s_b).size < 2:
            continue
        b_fit = compute_ols_power_law(s_b, kl_b)
        boot_gammas.append(b_fit["gamma_hat"])
        boot_a.append(b_fit["a_hat"])

    boot_gamma_arr = np.asarray(boot_gammas, dtype=np.float64)
    boot_a_arr = np.asarray(boot_a, dtype=np.float64)

    gamma_ci_95 = [
        float(np.percentile(boot_gamma_arr, 2.5)),
        float(np.percentile(boot_gamma_arr, 97.5)),
    ]
    a_ci_95 = [
        float(np.percentile(boot_a_arr, 2.5)),
        float(np.percentile(boot_a_arr, 97.5)),
    ]

    loo_diagnostics = []
    for i in range(n):
        mask = np.arange(n) != i
        loo_fit = compute_ols_power_law(s_arr[mask], kl_arr[mask])
        loo_diagnostics.append(
            {
                "dropped_regime": labels[i],
                "dropped_s": float(s_arr[i]),
                "dropped_kl_mean": float(kl_arr[i]),
                "gamma_loo": loo_fit["gamma_hat"],
                "a_loo": loo_fit["a_hat"],
                "delta_gamma": loo_fit["gamma_hat"] - fit["gamma_hat"],
            }
        )

    result = {
        "source_report": str(args.report),
        "regimes": labels,
        "s_values": [float(x) for x in s_arr],
        "kl_mean_values": [float(x) for x in kl_arr],
        "ols": fit,
        "bootstrap": {
            "n_requested": args.n_boot,
            "n_valid": int(boot_gamma_arr.size),
            "seed": args.seed,
            "gamma_mean": float(np.mean(boot_gamma_arr)),
            "gamma_std": float(np.std(boot_gamma_arr, ddof=1)),
            "gamma_ci_95": gamma_ci_95,
            "a_ci_95": a_ci_95,
        },
        "leave_one_out": loo_diagnostics,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"gamma_hat={fit['gamma_hat']:.6f}, a_hat={fit['a_hat']:.6f}, "
        f"r2_kl={fit['r2_kl']:.6f}, 95% CI=[{gamma_ci_95[0]:.6f}, {gamma_ci_95[1]:.6f}]"
    )


if __name__ == "__main__":
    main()
