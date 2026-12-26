"""Tests for scripts/ablation_ood_pollution_oracle.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.ablation_ood_pollution_oracle import (
    DEFAULT_OUT_JSON,
    DEFAULT_TRACE_DIR,
    allocate_sensitivity_budgets,
    compute_layer_sensitivities,
    run_ablation_a_ood,
    run_ablation_b_pollution,
    run_ablation_c_belady,
)


def test_real_trace_dir_exists() -> None:
    if not (
        DEFAULT_TRACE_DIR.is_dir()
        and (DEFAULT_TRACE_DIR / "meta.json").is_file()
        and (DEFAULT_TRACE_DIR / "gate_biases_fp32.npy").is_file()
    ):
        pytest.skip(f"External trace directory not present: {DEFAULT_TRACE_DIR}")


def test_sensitivity_budget_conservation() -> None:
    sens = compute_layer_sensitivities(40)
    layer_ids = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36]
    total = 1800
    budgets = allocate_sensitivity_budgets(total, layer_ids, sens, 384)
    assert sum(budgets.values()) <= total
    assert all(1 <= v <= 384 for v in budgets.values())
    assert budgets[0] >= budgets[36]


def test_ablation_functions_on_synthetic_traces() -> None:
    rng = np.random.default_rng(7)
    n_experts = 64
    topk = 6
    layer_ids = [0, 8, 16]
    topk_by_layer = {lid: rng.integers(0, n_experts, size=(120, topk), dtype=np.int32) for lid in layer_ids}
    scores_by_layer = {lid: rng.random((120, n_experts), dtype=np.float32) for lid in layer_ids}
    gate_b = rng.random((40, n_experts), dtype=np.float32)
    sens = compute_layer_sensitivities(40)

    a = run_ablation_a_ood(topk_by_layer, n_experts, sens, resident_fraction=0.48, nb_values=(8, 1))
    assert set(a.keys()) == {"nb=8", "nb=1"}
    assert 0.0 <= a["nb=8"]["ood_first50_to_second50"]["hit_rate"] <= 1.0

    b = run_ablation_b_pollution(topk_by_layer, n_experts, resident_fraction=0.48, nb_values=(8, 1))
    assert "hotroute_pinned_scratch_p0.75" in b["nb=8"]

    c = run_ablation_c_belady(
        topk_by_layer, scores_by_layer, gate_b, n_experts, sens, ratios=(0.35, 0.80), nb_values=(8,)
    )
    assert c["nb=8"]["r=0.80"]["belady_optimal_hit_rate"] >= c["nb=8"]["r=0.35"]["belady_optimal_hit_rate"]


def test_output_json_exists_and_schema() -> None:
    if not DEFAULT_OUT_JSON.exists():
        if not DEFAULT_TRACE_DIR.is_dir():
            pytest.skip(f"External trace directory not present: {DEFAULT_TRACE_DIR}")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "ablation_ood_pollution_oracle.py"),
            "--stride",
            "8",
        ]
        subprocess.run(cmd, check=True)
    data = json.loads(DEFAULT_OUT_JSON.read_text())
    assert set(data.keys()) >= {"meta", "ablation_a_ood", "ablation_b_pollution", "ablation_c_belady"}
    for nb_key in ("nb=8", "nb=1"):
        assert nb_key in data["ablation_a_ood"]
        assert nb_key in data["ablation_b_pollution"]
        assert nb_key in data["ablation_c_belady"]
