"""Smoke and contract tests for all 8 decomposed LuckyRoute facades."""

from __future__ import annotations

import numpy as np

from luckyroute import (
    batch_scheduler,
    burst_spec,
    dynamic_router,
    generalize_eval,
    omlx_plugin,
    online_luckyroute,
    tiered_precision,
    unified_engine,
)


def test_burst_spec_facade_cpu() -> None:
    router = burst_spec.TreeBatchUnionRouter(batch_union=True)
    assert router is not None
    assert hasattr(burst_spec, "AdaptiveBurstController")
    assert hasattr(burst_spec, "SuffixAutomatonDrafter")


def test_generalize_eval_facade_cpu() -> None:
    assert hasattr(generalize_eval, "run_generalization_study")
    assert hasattr(generalize_eval, "load_frontier_model")
    assert callable(generalize_eval.main)


def test_tiered_precision_facade_cpu() -> None:
    cfg = tiered_precision.TieredAllocatorConfig(
        n_layers=4,
        n_experts=32,
        bytes_per_expert_4bit=1024,
        bytes_per_expert_2bit=512,
        ram_budget_bytes=4 * 16 * 1024,
        tau_ssd_ms=10.0,
        tau_deq_ms=0.2,
    )
    alloc = tiered_precision.TieredPrecisionAllocator(cfg)
    assert alloc is not None
    assert hasattr(tiered_precision, "TIER_HOT_4BIT")


def test_batch_scheduler_facade_cpu() -> None:
    cfg = batch_scheduler.AffinitySchedulerConfig(batch_budget=2)
    sched = batch_scheduler.AffinityBatchScheduler(cfg)
    assert sched is not None
    assert hasattr(batch_scheduler, "RequestExpertProfile")


def test_omlx_plugin_facade_cpu() -> None:
    cfg = omlx_plugin.HotRouteConfig()
    gate_cfg = omlx_plugin.EntropyGateConfig()
    assert cfg is not None
    assert gate_cfg is not None
    assert hasattr(omlx_plugin, "HotRouteRuntime")


def test_online_luckyroute_facade_cpu() -> None:
    rng = np.random.default_rng(2)
    a = rng.standard_normal(16)
    b = a + 0.05 * rng.standard_normal(16)
    assert online_luckyroute.spearman_corr(a, b) > 0.7
    cfg = online_luckyroute.OnlineLuckyRouteConfig(
        n_layers=2, n_experts=16, topk=2, total_slots=12, cap_lo=4, cap_hi=8
    )
    router = online_luckyroute.OnlineSelfCalibratingLuckyRoute(cfg)
    assert router is not None


def test_unified_engine_facade_cpu() -> None:
    cfg = unified_engine.UnifiedEngineConfig(
        n_layers=2,
        n_experts=16,
        topk=2,
        total_slots=12,
        cap_lo=4,
        cap_hi=8,
        enabled=False,
    )
    engine = unified_engine.UnifiedLuckyRouteEngine(cfg)
    rng = np.random.default_rng(3)
    scores = rng.standard_normal((2, 16)).astype(np.float32)
    bias = np.zeros(16, dtype=np.float32)
    idx, weights = unified_engine.route_exact_identity_scores_numpy(scores, bias, topk=2)
    assert idx.shape == (2, 2)
    assert weights.shape == (2, 2)
    assert engine.cfg.n_layers == 2


def test_dynamic_router_facade_cpu() -> None:
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((3, 16)).astype(np.float32)
    ent, probs, gate = dynamic_router.compute_normalized_entropy(logits)
    assert ent.shape == (3,)
    assert probs.shape == (3, 16)
    assert gate.shape == (3,)
    cfg = dynamic_router.EntropyGateConfig()
    assert cfg is not None


def test_generalization_cli_help_runs(monkeypatch, capsys):
    import sys
    import pytest

    monkeypatch.setattr(sys, "argv", ["generalize_eval", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        generalize_eval.main()
    assert exit_info.value.code == 0
    assert "--model-dir" in capsys.readouterr().out


def test_slot_guard_resident_bitsets_span_words():
    cfg = batch_scheduler.SlotGuardConfig(n_layers=2, n_experts=67, capacities=(65, 1))
    guard = batch_scheduler.MultiTenantSlotGuard(cfg)
    assert guard.resident_bitsets().tolist() == [[(1 << 64) - 1, 1], [1, 0]]
