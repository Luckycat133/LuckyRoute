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
    cfg = tiered_precision.TieredAllocatorConfig(num_layers=4, num_experts=32)
    alloc = tiered_precision.TieredPrecisionAllocator(cfg)
    assert alloc is not None
    assert hasattr(tiered_precision, "TIER_HOT_4BIT")


def test_batch_scheduler_facade_cpu() -> None:
    cfg = batch_scheduler.AffinitySchedulerConfig(n_layers=2, n_experts=16, max_batch_size=2)
    sched = batch_scheduler.AffinityBatchScheduler(cfg)
    prof_a = batch_scheduler.RequestExpertProfile(request_id="a", n_layers=2, n_experts=16)
    prof_b = batch_scheduler.RequestExpertProfile(request_id="b", n_layers=2, n_experts=16)
    prof_a.update_layer(0, [0, 1])
    prof_b.update_layer(0, [1, 2])
    sched.register_request(prof_a)
    sched.register_request(prof_b)
    assert sched is not None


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
    cfg = online_luckyroute.OnlineLuckyRouteConfig(n_layers=2, n_experts=16, topk=2, total_slots=12, cap_lo=4, cap_hi=8)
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
    logits = np.random.default_rng(3).standard_normal((2, 16)).astype(np.float32)
    out = unified_engine.route_exact_identity_scores_numpy(logits, topk=2)
    assert out.shape == (2, 2)
    assert engine.config.n_layers == 2


def test_dynamic_router_facade_cpu() -> None:
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((3, 16)).astype(np.float32)
    ent, probs, gate = dynamic_router.compute_normalized_entropy(logits)
    assert ent.shape == (3,)
    assert probs.shape == (3, 16)
    assert gate.shape == (3,)
    cfg = dynamic_router.EntropyGateConfig()
    assert cfg is not None
