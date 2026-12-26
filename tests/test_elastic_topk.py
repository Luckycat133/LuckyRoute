"""Pure-CPU tests for 3-Action Elastic-K LuckyRoute (`luckyroute/elastic_topk.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from luckyroute.elastic_topk import (
    ACTION_DROP,
    ACTION_KEEP,
    ACTION_SUBSTITUTE,
    ElasticTopKConfig,
    compute_layer_k_min,
    route_three_action_batch_union_numpy,
    evaluate_real_deepseek_elastic_topk,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_DEEPSEEK_TRACE_DIR = Path(
    "/Users/jack/.gemini/antigravity/brain/f6f5473f-ffad-43ae-8e20-49451be1e693/scratch/moe_predictor/data"
)


def _synth_batch(seed: int = 0, nb: int = 8, ne: int = 64):
    rng = np.random.default_rng(seed)
    # Realistic peaked score distribution where top-3 carry most weight and rank 5-6 carry tiny tail mass
    scores = np.exp(rng.normal(-1.5, 1.4, size=(nb, ne))).astype(np.float32)
    bias = rng.normal(0.0, 0.05, size=(ne,)).astype(np.float32)
    res_mask = np.zeros(ne, dtype=bool)
    res_mask[: ne // 2] = True
    return scores, bias, res_mask


def test_zero_cost_exact_identity() -> None:
    """When lam_ssd == 0 and lam_ram == 0, output is bit-identical to exact Top-K."""
    scores, bias, res_mask = _synth_batch(seed=7)
    cfg = ElasticTopKConfig(n_layers=40, topk=6, lam_ssd=0.0, lam_ram=0.0)
    res = route_three_action_batch_union_numpy(
        lid=35, scores=scores, bias=bias, resident_mask=res_mask, layer_sensitivity=0.01, cfg=cfg
    )
    eff = scores + bias[None, :]
    exact_idx = np.argsort(-eff, axis=-1, kind="stable")[:, :6].astype(np.uint32)
    assert np.array_equal(res.indices, exact_idx)
    assert res.n_dropped == 0
    assert res.n_substituted == 0
    assert res.distortion_proxy == 0.0
    assert np.allclose(np.sum(res.weights, axis=-1), 1.0, atol=1e-6)


def test_shallow_layers_never_drop() -> None:
    """Shallow protected layers strictly preserve all K active experts (0 drops)."""
    scores, bias, res_mask = _synth_batch(seed=11)
    cfg = ElasticTopKConfig(
        n_layers=40, topk=6, shallow_protected_layers=10, k_min_deep=4, lam_ssd=0.5, lam_ram=0.2
    )
    for lid in range(10):
        assert compute_layer_k_min(lid, 40, 6, 10, 4) == 6
        res = route_three_action_batch_union_numpy(
            lid=lid, scores=scores, bias=bias, resident_mask=res_mask, layer_sensitivity=1.0, cfg=cfg
        )
        assert res.n_dropped == 0
        assert np.all(res.active_mask)


def test_three_action_strictly_beats_two_action_and_prunes_100pct_resident_ram() -> None:
    """3-Action Elastic-K cuts RAM unique expert loads even at 100% RAM residency with weight conservation."""
    scores, bias, _ = _synth_batch(seed=42, nb=8, ne=128)
    full_res = np.ones(128, dtype=bool)
    cfg = ElasticTopKConfig(
        n_layers=40,
        topk=6,
        shallow_protected_layers=10,
        k_min_deep=4,
        lam_ssd=0.08,
        lam_ram=0.015,
        max_drop_weight=0.20,
    )
    res_3 = route_three_action_batch_union_numpy(
        lid=38, scores=scores, bias=bias, resident_mask=full_res, layer_sensitivity=0.005, cfg=cfg
    )
    res_2 = route_three_action_batch_union_numpy(
        lid=38,
        scores=scores,
        bias=bias,
        resident_mask=full_res,
        layer_sensitivity=0.005,
        cfg=cfg,
        allow_drop=False,
    )
    # 100% resident: 3-action drops low-mass singleton tail experts, cutting unique RAM reads!
    assert res_3.n_dropped > 0
    assert res_3.routed_unique_experts < res_3.exact_unique_experts
    assert res_3.routed_unique_experts <= res_2.routed_unique_experts
    # Weight renormalization & dropped-slot index safety (never introduces extra expert)
    assert np.allclose(np.sum(res_3.weights, axis=-1), 1.0, atol=1e-5)
    dropped_mask = res_3.actions == ACTION_DROP
    assert np.all(res_3.weights[dropped_mask] == 0.0)
    # Rank-0 is strictly protected
    assert np.all(res_3.actions[:, 0] == ACTION_KEEP)


def test_stage2_batch_union_monotonicity() -> None:
    """Enabling Stage-2 batch-union free-ride never increases unique experts or cold misses."""
    scores, bias, res_mask = _synth_batch(seed=99, nb=8, ne=64)
    cfg_no_bu = ElasticTopKConfig(
        n_layers=40, topk=6, lam_ssd=0.12, lam_ram=0.015, batch_union=False
    )
    cfg_bu = ElasticTopKConfig(
        n_layers=40, topk=6, lam_ssd=0.12, lam_ram=0.015, batch_union=True
    )
    r0 = route_three_action_batch_union_numpy(
        lid=32, scores=scores, bias=bias, resident_mask=res_mask, layer_sensitivity=0.01, cfg=cfg_no_bu
    )
    r1 = route_three_action_batch_union_numpy(
        lid=32, scores=scores, bias=bias, resident_mask=res_mask, layer_sensitivity=0.01, cfg=cfg_bu
    )
    assert r1.routed_unique_experts <= r0.routed_unique_experts
    assert r1.routed_cold_misses <= r0.routed_cold_misses
    assert r1.distortion_proxy <= r0.distortion_proxy + 1e-12


def test_real_deepseek_40_layer_elastic_topk() -> None:
    """Verify 3-Action Elastic-K on real 40-layer DeepSeek-V4.1 router traces (offload + 100% resident)."""
    if not (REAL_DEEPSEEK_TRACE_DIR / "gate_biases_fp32.npy").exists():
        pytest.skip("Real DeepSeek-V4.1 trace directory not present")
    pjson = REPO_ROOT / "artifacts" / "deepseek_v41_profiles_v2.json"

    offload = evaluate_real_deepseek_elastic_topk(
        REAL_DEEPSEEK_TRACE_DIR, pjson, nb=8, n_batches=16, resident_fraction=0.48
    )
    m3 = offload["modes"]["three_action_elastic"]
    m2 = offload["modes"]["two_action_sub"]
    assert m3["ssd_miss_cut_pct"] > 50.0
    assert m3["ram_unique_cut_pct"] > m2["ram_unique_cut_pct"]
    assert m3["distortion_per_token"] <= m2["distortion_per_token"] * 1.05 + 1e-6

    resident = evaluate_real_deepseek_elastic_topk(
        REAL_DEEPSEEK_TRACE_DIR, pjson, nb=8, n_batches=16, resident_fraction=1.0
    )
    r3 = resident["modes"]["three_action_elastic"]
    assert r3["ram_unique_cut_pct"] > 5.0
    assert r3["cold_ssd_misses"] == 0


def test_omlx_plugin_elastic_k_env_default_off_and_opt_in(monkeypatch) -> None:
    """OMLX_HOTROUTE_ELASTIC_K defaults to off and activates cleanly when set to 1."""
    from luckyroute.omlx_plugin import load_profile_runtime

    pjson = REPO_ROOT / "artifacts" / "deepseek_v41_profiles_v2.json"
    monkeypatch.delenv("OMLX_HOTROUTE_ELASTIC_K", raising=False)
    rt_off = load_profile_runtime(pjson, "lucky_pareto_v4")
    assert rt_off.elastic_k_enabled is False

    monkeypatch.setenv("OMLX_HOTROUTE_ELASTIC_K", "1")
    rt_on = load_profile_runtime(pjson, "lucky_pareto_v4")
    assert rt_on.elastic_k_enabled is True

