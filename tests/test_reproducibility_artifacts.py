"""Tests for CPU-only reproducibility artifacts and gamma bootstrap fit."""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pareto_report_and_gamma_bootstrap_artifacts() -> None:
    report_path = REPO_ROOT / "artifacts" / "pareto_report.json"
    ci_path = REPO_ROOT / "benchmarks" / "results" / "gamma_bootstrap_ci.json"

    assert report_path.is_file(), "Missing artifacts/pareto_report.json"
    assert ci_path.is_file(), "Missing benchmarks/results/gamma_bootstrap_ci.json"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    ci = json.loads(ci_path.read_text(encoding="utf-8"))

    quality = report["quality"]
    exact_miss = quality["exact"]["cold_miss_rate"]
    expected_s = [
        exact_miss - quality["uniform_d020"]["cold_miss_rate"],
        exact_miss - quality["uniform_d040"]["cold_miss_rate"],
        exact_miss - quality["uniform_d070"]["cold_miss_rate"],
    ]
    expected_kl = [
        quality["uniform_d020"]["kl_mean"],
        quality["uniform_d040"]["kl_mean"],
        quality["uniform_d070"]["kl_mean"],
    ]

    assert len(ci["s_values"]) == 3
    for got, exp in zip(ci["s_values"], expected_s):
        assert math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-12)
    for got, exp in zip(ci["kl_mean_values"], expected_kl):
        assert math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-12)

    ols = ci["ols"]
    assert math.isclose(ols["gamma_hat"], 2.361, rel_tol=5e-3)
    assert math.isclose(ols["a_hat"], 3.0930, rel_tol=5e-2)
    assert ols["r2_kl"] > 0.99
    assert ols["gamma_hat"] > 1.0

    boot = ci["bootstrap"]
    assert boot["n_requested"] == 1000
    assert boot["n_valid"] > 0
    low, high = boot["gamma_ci_95"]
    assert low <= ols["gamma_hat"] <= high

    assert len(ci["leave_one_out"]) == 3


def test_appendix_gamma_matches_ols() -> None:
    appendix_path = REPO_ROOT / "docs" / "paper" / "appendix.tex"
    ci_path = REPO_ROOT / "benchmarks" / "results" / "gamma_bootstrap_ci.json"

    appendix_text = appendix_path.read_text(encoding="utf-8")
    ci = json.loads(ci_path.read_text(encoding="utf-8"))

    assert r"\hat{\gamma} = 2.361" in appendix_text
    assert abs(ci["ols"]["gamma_hat"] - 2.361) < 0.01
