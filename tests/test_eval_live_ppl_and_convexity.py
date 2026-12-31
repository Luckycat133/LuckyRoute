"""Unit tests for scripts/eval_live_ppl_and_convexity.py."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_live_ppl_and_convexity import (
    EVAL_MODES,
    SWEEP_DELTAS,
    _extract_miss_frac,
    compute_ols_power_law,
    fit_power_law_bootstrap,
    format_summary_markdown,
    route_elastic_bu_mlx,
)


def test_constants_and_modes() -> None:
    assert len(SWEEP_DELTAS) == 10
    assert SWEEP_DELTAS[0] == 0.05
    assert SWEEP_DELTAS[-1] == 0.85
    assert "calibrated_luckyroute" in EVAL_MODES
    assert "elastic_k" in EVAL_MODES


def test_fit_power_law_bootstrap_known_gamma() -> None:
    s_vals = [0.02 + 0.02 * i for i in range(10)]
    gamma_true = 2.3
    a_true = 0.05
    kl_vals = [a_true * (s ** gamma_true) for s in s_vals]

    fit = fit_power_law_bootstrap(s_vals, kl_vals, n_boot=300, seed=42)
    assert fit["n_points"] == 10
    assert fit["df"] == 8
    assert math.isclose(fit["gamma_hat"], gamma_true, rel_tol=1e-6)
    assert math.isclose(fit["a_hat"], a_true, rel_tol=1e-6)
    assert math.isclose(fit["r2_log"], 1.0, rel_tol=1e-6)
    low, high = fit["gamma_ci_95"]
    assert low <= fit["gamma_hat"] <= high


def test_fit_power_law_bootstrap_degenerate_inputs() -> None:
    fit_empty = fit_power_law_bootstrap([], [], n_boot=50, seed=42)
    assert fit_empty["n_points"] == 0
    assert fit_empty["df"] == 0
    assert fit_empty["n_boot_valid"] == 0
    assert math.isnan(fit_empty["gamma_hat"])

    fit_single = fit_power_law_bootstrap([0.1], [0.01], n_boot=50, seed=42)
    assert fit_single["n_points"] == 1
    assert fit_single["df"] == 0
    assert math.isnan(fit_single["gamma_hat"])

    fit_zeros = fit_power_law_bootstrap([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], n_boot=50, seed=42)
    assert fit_zeros["n_points"] == 0
    assert math.isnan(fit_zeros["a_hat"])


def test_compute_ols_power_law_direct() -> None:
    ols = compute_ols_power_law([0.1, 0.2, 0.4, 0.8], [0.01, 0.04, 0.16, 0.64])
    assert math.isclose(ols["gamma_hat"], 2.0, rel_tol=1e-6)
    assert math.isclose(ols["r2_kl"], 1.0, rel_tol=1e-6)


def test_format_summary_markdown() -> None:
    report = {
        "benchmark": "Test Report",
        "model_dir": "demo",
        "vm_swapusage": "0.00M",
        "convexity_fit": {
            "n_points": 10,
            "df": 8,
            "gamma_hat": 2.3,
            "a_hat": 0.05,
            "r2_log": 1.0,
            "gamma_ci_95": [2.29, 2.31],
        },
        "sweep": [
            {"delta": 0.05, "s": 0.03, "cold_miss_rate": 0.27, "kl_mean": 0.001, "ppl": 10.01, "delta_ppl_pct": 0.1}
        ],
        "modes": {
            "exact": {"ppl": 10.0, "delta_ppl_pct": 0.0, "kl_mean": 0.0, "cold_miss_rate": 0.30}
        },
    }
    md = format_summary_markdown(report)
    assert "# Test Report" in md
    assert "df=8" in md
    assert "exact" in md


def test_dry_run_cli_exit_zero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_live_ppl_and_convexity.py"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "gamma_hat=2.3000" in proc.stdout


def test_mlx_elastic_k_online_and_miss_frac() -> None:
    import mlx.core as mx
    import numpy as np

    from luckyroute.omlx_plugin import HotRouteConfig, HotRouteRuntime

    assert math.isclose(_extract_miss_frac({"cold_miss_rate_pct": 25.0}), 0.25)
    assert math.isclose(_extract_miss_frac({"cold_miss_rate": 0.12, "cold_miss_rate_pct": 25.0}), 0.12)

    n_layers, n_experts, topk, nb = 4, 32, 4, 2
    scores = mx.array(np.random.default_rng(0).random((nb, n_experts)).astype(np.float32))
    bias = mx.zeros((n_experts,), dtype=mx.float32)
    in_ram = mx.array(np.arange(n_experts) < 16)

    rt = HotRouteRuntime(HotRouteConfig(mode="calibrated", zero_shot_online=True), n_layers=4)
    rt.topk = 2
    for _ in range(20):
        for lid in range(4):
            rt.record_layer_miss(lid, n_miss=4, n_routes=8, router_entropy=1.2, router_margin=0.2)
    assert rt._online_delta_version > 0
    assert float(mx.max(rt.cold_penalty_vec(3, in_ram, cache_ver=-1))) > float(mx.max(rt.cold_penalty_vec(0, in_ram, cache_ver=-1)))
    pen = rt.cold_penalty_vec(1, in_ram, cache_ver=-1)
    assert pen is not None

    idx, w = route_elastic_bu_mlx(
        mx,
        scores,
        bias,
        in_ram,
        lid=1,
        n_layers=n_layers,
        topk=topk,
        route_scale=2.5,
        pen=pen,
    )
    mx.eval(idx, w)
    assert idx.shape == (nb, topk)
    assert w.shape == (nb, topk)
    assert np.all(np.isfinite(np.array(w)))


def test_route_elastic_bu_mlx_3d_bias() -> None:
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(7)
    scores = mx.array(rng.random((1, 8, 16)).astype(np.float32))
    bias = mx.array(rng.random((1, 8, 16)).astype(np.float32))
    in_ram = mx.array(np.arange(16) < 8)
    idx, w = route_elastic_bu_mlx(mx, scores, bias, in_ram, lid=1, n_layers=4, topk=4, route_scale=2.0)
    mx.eval(idx, w)
    assert idx.shape == (1, 8, 4) and w.shape == (1, 8, 4)


def test_route_elastic_bu_mlx_nb256() -> None:
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(11)
    topk = 4
    scores = mx.array(rng.random((1, 256, 32)).astype(np.float32))
    bias = mx.array(rng.random((1, 256, 32)).astype(np.float32))
    in_ram = mx.array(np.arange(32) < 16)
    idx, w = route_elastic_bu_mlx(mx, scores, bias, in_ram, lid=1, n_layers=8, topk=topk, route_scale=2.0)
    mx.eval(idx, w)
    assert idx.shape == (1, 256, topk)
    assert w.shape == (1, 256, topk)
    assert np.all(np.isfinite(np.array(w)))



def test_markdown_reads_percentage_field_without_silent_zero():
    modes = {"calibrated_luckyroute": {"cold_miss_rate_pct": 3.34}}
    assert "0.03340" in format_summary_markdown({"modes": modes})


def test_public_report_distinguishes_margin_and_redacts_model_path():
    md = format_summary_markdown({
        "model_dir": "private-root/DeepSeek-V4.1-Flash-1214",
        "modes": {"cecar_matched": {"cold_miss_rate_pct": 2.14}},
    })
    assert "private-root" not in md and "cecar_matched" not in md
    assert "simulated residency" in md and "Resident margin 0.42" in md
    assert "0.02140" in md
