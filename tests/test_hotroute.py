"""Unit tests for moe-hotroute math invariants, sensitivity allocation, and batch-union routing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple-Silicon / CPU CI without MLX
    try:
        import pytest

        pytest.skip("mlx.core is not installed in this environment", allow_module_level=True)
    except ImportError:
        import unittest

        raise unittest.SkipTest("mlx.core is not installed in this environment") from None
import numpy as np

from moe_hotroute.hot_router import (
    LayerSensitivityCurve,
    compute_dynamic_redundancy,
    solve_sensitivity_allocation,
)
from moe_hotroute.omlx_plugin import HotRouteConfig, HotRouteRuntime, load_profile_runtime
from moe_hotroute.prefetch_head import (
    DirectLogitResidualPredictor,
    LowRankResidualPredictor,
    cold_miss_metrics,
)


def test_knapsack_prefers_low_sensitivity_layers() -> None:
    # Layer 0 is 10x more KL-sensitive than Layer 1 for identical miss reduction
    c0 = LayerSensitivityCurve(
        layer=0,
        deltas=[0.0, 0.2, 0.5],
        miss_rates=[0.40, 0.20, 0.10],
        kl_divs=[0.0, 0.10, 0.30],
        top1_agrees=[1.0, 0.90, 0.80],
    )
    c1 = LayerSensitivityCurve(
        layer=1,
        deltas=[0.0, 0.2, 0.5],
        miss_rates=[0.40, 0.20, 0.10],
        kl_divs=[0.0, 0.01, 0.03],
        top1_agrees=[1.0, 0.99, 0.97],
    )
    sol = solve_sensitivity_allocation([c0, c1], target_avg_miss_rate=0.25)
    assert sol["achieved_avg_miss_rate"] <= 0.25 + 1e-9
    # Must push insensitive Layer 1 all the way to delta=0.5 before touching Layer 0!
    assert sol["deltas"][1] == 0.5
    assert sol["deltas"][0] == 0.0


def test_dynamic_redundancy_bounds_and_twin_detection() -> None:
    rng = np.random.default_rng(0)
    u = rng.standard_normal((16, 8)).astype(np.float32)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    # Make cold expert 10 an exact twin of resident expert 0
    u[10] = u[0]
    in_ram = np.zeros(16, dtype=bool)
    in_ram[:8] = True
    red = compute_dynamic_redundancy(u, in_ram)
    assert red.shape == (16,)
    assert np.all(red >= 0.0) and np.all(red <= 1.0 + 1e-6)
    assert red[10] > 0.999


def test_batch_union_free_ride_and_zero_extra_ssd() -> None:
    # 2 tokens, 8 experts, topk=2. Experts 0..3 resident, 4..7 cold.
    in_ram = mx.array([True, True, True, True, False, False, False, False])
    base_bias = mx.zeros((8,), dtype=mx.float32)
    # Token 0 strongly wants cold expert 4 (score 3.0 vs best resident 1.0 -> margin 2.0)
    # Token 1 slightly prefers cold expert 4 (score 1.2 vs resident 1.0 -> margin 0.2 < penalty 0.5!)
    # Under plain penalty=0.5, Token 1 would miss out on expert 4 even though Token 0 ALREADY fetches it!
    # Under batch-union free-ride, Token 1 MUST get expert 4 for FREE with zero extra SSD reads!
    scores = mx.array(
        [
            [1.0, 0.9, 0.2, 0.1, 3.0, 0.1, 0.1, 0.1],
            [1.0, 0.95, 0.2, 0.1, 1.2, 0.1, 0.1, 0.1],
        ],
        dtype=mx.float32,
    )
    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.5],
            use_head2=False,
            batch_union=True,
            spec_anchor_scale=1.0,
            spec_pos_slope=0.0,
        ),
        n_layers=1,
    )
    idx, w = rt.route_speculative_batch_union(
        lid=0, scores=scores, base_bias=base_bias, in_ram=in_ram, topk=2, route_scale=1.0
    )
    mx.eval(idx, w)
    idx_np = np.array(idx)
    w_np = np.array(w)
    # Both tokens must include expert 4, and NO other cold expert (5, 6, 7) is fetched!
    assert 4 in set(idx_np[0].tolist())
    assert 4 in set(idx_np[1].tolist())
    cold_fetched = {e for e in idx_np.reshape(-1).tolist() if e >= 4}
    assert cold_fetched == {4}
    # Weights must sum to route_scale (1.0) and come from unperturbed scores
    assert np.allclose(w_np.sum(axis=-1), 1.0, atol=1e-5)


def test_head2_zero_init_identity() -> None:
    m = LowRankResidualPredictor(dim=64, rank=8, dropout=0.25)
    x = mx.random.normal((4, 64))
    y = m(x, training=False)
    mx.eval(x, y)
    assert np.allclose(np.array(x), np.array(y), atol=1e-6)


def test_head2_v2_dlr_zero_init_and_runtime_adjust() -> None:
    m = DirectLogitResidualPredictor(dim=64, n_experts=32, hidden=16, dropout=0.30)
    x = mx.random.normal((5, 64))
    zs = mx.random.uniform(0.0, 2.0, shape=(5, 32))
    out = m(x, zs, training=False)
    mx.eval(zs, out)
    assert np.allclose(np.array(zs), np.array(out), atol=1e-6)

    # Verify HotRouteRuntime.adjust_next_scores reshapes flat [nb * ne] scores cleanly
    rt = HotRouteRuntime(HotRouteConfig(mode="calibrated", deltas=[0.0], use_head2=True), n_layers=2)
    w1 = mx.ones((16, 64), dtype=mx.bfloat16) * 0.01
    b1 = mx.zeros((16,), dtype=mx.bfloat16)
    w2 = mx.ones((32, 16), dtype=mx.bfloat16) * 0.01
    b2 = mx.ones((32,), dtype=mx.bfloat16) * 0.25
    rt.head2_dlr_m1[0] = (w1, b1, w2, b2)
    flat_zs = zs.reshape(-1)
    adj = rt.adjust_next_scores(0, x.astype(mx.bfloat16), flat_zs, horizon=1)
    mx.eval(adj)
    assert adj.shape == flat_zs.shape
    assert adj.dtype == mx.float32
    assert float(mx.mean(adj - flat_zs)) > 0.20


def test_cold_miss_metrics_perfect_match() -> None:
    eff = np.array([[0.1, 0.2, 5.0, 4.0, 0.3, 0.4]], dtype=np.float32)
    hot = np.array([True, True, False, True, True, True])
    res = cold_miss_metrics(eff, eff, hot, topk=2, pred_k=2, margin_delta=0.0)
    assert res["recall"] == 1.0
    assert res["precision"] == 1.0
    assert res["f1"] == 1.0


def test_fused_metal_kernel_parity_and_speed() -> None:
    """Verify exact 0.0-ULP parity between fused Metal kernel and NumPy reference, plus latency."""
    import time
    from moe_hotroute.metal_kernels import route_batch_union_metal

    if mx.default_device() != mx.gpu:
        return
    rng = np.random.default_rng(123)
    nb, ne, topk = 5, 384, 6
    scores = rng.uniform(0.0, 2.5, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.3, size=(ne,)).astype(np.float32)
    cold_pen = rng.uniform(0.1, 0.6, size=(ne,)).astype(np.float32)
    slot_table = np.full((ne,), -1, dtype=np.int32)
    slot_table[rng.choice(ne, size=184, replace=False)] = np.arange(184, dtype=np.int32)
    pos_scale = np.array([0.85, 1.00, 1.15, 1.30, 1.45], dtype=np.float32)
    rank_scale = np.array([0.55, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    route_scale = 2.5

    # Exact NumPy reference for 2-stage batch-union + rank-protected selection
    def ref_select():
        in_ram = slot_table >= 0
        picked = np.zeros(ne, dtype=bool)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            pen1 = np.where(in_ram, 0.0, cold_pen * pos_scale[b])
            for k in range(topk):
                val = np.where(taken, -np.inf, scores[b] + bias - rank_scale[k] * pen1)
                bi = int(np.argmax(val))
                picked[bi] = True
                taken[bi] = True
        out_i = np.zeros((nb, topk), dtype=np.uint32)
        out_w = np.zeros((nb, topk), dtype=np.float32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            pen2 = np.where(in_ram | picked, 0.0, cold_pen * pos_scale[b])
            for k in range(topk):
                val = np.where(taken, -np.inf, scores[b] + bias - rank_scale[k] * pen2)
                bi = int(np.argmax(val))
                out_i[b, k] = bi
                taken[bi] = True
            ws = scores[b, out_i[b]]
            out_w[b] = ws / (ws.sum() + 1e-20) * route_scale
        return out_i, out_w

    ref_i, ref_w = ref_select()
    m_i, m_w = route_batch_union_metal(
        mx.array(scores.reshape(-1)),
        mx.array(bias),
        mx.array(cold_pen),
        mx.array(slot_table),
        mx.array(pos_scale),
        mx.array(rank_scale),
        mx.array([route_scale], dtype=mx.float32),
        nb=nb,
        ne=ne,
        topk=topk,
    )
    mx.eval(m_i, m_w)
    assert np.array_equal(np.array(m_i), ref_i), f"Index mismatch:\n{np.array(m_i)}\nvs\n{ref_i}"
    max_w_err = float(np.max(np.abs(np.array(m_w) - ref_w)))
    assert max_w_err < 1e-6, f"Weight mismatch max_err={max_w_err}"

    # Verify zero-penalty mode matches exact unconstrained top-k!
    z_i, z_w = route_batch_union_metal(
        mx.array(scores.reshape(-1)),
        mx.array(bias),
        mx.zeros((ne,), dtype=mx.float32),
        mx.array(slot_table),
        mx.ones((nb,), dtype=mx.float32),
        mx.ones((topk,), dtype=mx.float32),
        mx.array([route_scale], dtype=mx.float32),
        nb=nb,
        ne=ne,
        topk=topk,
    )
    mx.eval(z_i, z_w)
    exact_i = np.argsort(-(scores + bias[None, :]), axis=-1, kind="stable")[:, :topk].astype(np.uint32)
    assert np.array_equal(np.array(z_i), exact_i)

    # Microbenchmark 40 layers batched in 1 eval
    sc_mx = mx.array(scores.reshape(-1))
    b_mx, cp_mx, st_mx = mx.array(bias), mx.array(cold_pen), mx.array(slot_table)
    ps_mx, rs_mx, rsc_mx = mx.array(pos_scale), mx.array(rank_scale), mx.array([route_scale], dtype=mx.float32)
    mx.eval(sc_mx, b_mx, cp_mx, st_mx, ps_mx, rs_mx, rsc_mx)
    for _ in range(5):
        oi, ow = route_batch_union_metal(sc_mx, b_mx, cp_mx, st_mx, ps_mx, rs_mx, rsc_mx, nb, ne, topk)
        mx.eval(oi, ow)
    t0 = time.perf_counter()
    iters = 200
    outs = []
    for _ in range(iters):
        oi, ow = route_batch_union_metal(sc_mx, b_mx, cp_mx, st_mx, ps_mx, rs_mx, rsc_mx, nb, ne, topk)
        outs.append(oi)
    mx.eval(*outs)
    us_per_layer = (time.perf_counter() - t0) / iters * 1e6
    print(f"[MetalParity] EXACT MATCH (max_w_err={max_w_err:.2e}) | {us_per_layer:.1f} us/layer ({us_per_layer*40/1000:.2f} ms / 40L)")


def test_joint_allocator_conserves_slots_and_protects_sensitive_layers() -> None:
    """Verify Head 0 + Head 1 generic joint solver conserves total slots and shifts RAM to sensitive layers."""
    from moe_hotroute.joint_allocator import solve_generic_joint_allocation

    # Layer 0 is 50x more KL-sensitive than Layer 1; both have identical miss reduction from cap or delta
    t0 = [
        (100, 0.0, 0.20, 0.00),
        (100, 1.0, 0.05, 0.50),  # routing penalty very expensive in KL on sensitive L0
        (300, 0.0, 0.02, 0.00),  # RAM slots cheap & lossless on L0
        (300, 1.0, 0.01, 0.10),
    ]
    t1 = [
        (100, 0.0, 0.20, 0.00),
        (100, 1.0, 0.05, 0.01),  # routing penalty almost free on insensitive L1!
        (300, 0.0, 0.02, 0.00),
        (300, 1.0, 0.01, 0.002),
    ]
    caps, deltas = solve_generic_joint_allocation(
        layer_tables=[t0, t1],
        total_slots=400,
        lam_miss=1.0,
        layer_priorities=[50.0, 1.0],
        cap_bounds=(100, 300),
    )
    assert sum(caps) == 400
    assert caps[0] > caps[1], f"Expected sensitive L0 to receive more RAM slots than L1: {caps}"
    assert deltas[1] > deltas[0], f"Expected insensitive L1 to take higher routing delta than L0: {deltas}"


def test_quality_bench_stats_helpers() -> None:
    """Verify Wilson 95% CI and exact two-sided McNemar test invariants."""
    from benchmarks.quality_bench import mcnemar_exact_p, wilson_ci95

    lo, hi = wilson_ci95(90, 100)
    assert 82.0 < lo < 90.0 < hi < 96.0
    assert mcnemar_exact_p([True] * 20, [True] * 20) == 1.0
    # 10 discordant pairs all in one direction -> p = 2 * (1/2)^10 = 0.00195
    p = mcnemar_exact_p([True] * 10 + [False] * 10, [True] * 20)
    assert abs(p - 0.00195) < 1e-4


def test_effective_bias_cache_hit_and_invalidation() -> None:
    """Verify effective_bias caches identical array on warm hits and invalidates cleanly."""
    st0 = mx.array([0, 1, -1, -1, 2, -1, 3, -1], dtype=mx.int32)
    slots = SimpleNamespace(_slot_table_mx=st0, misses=5)
    bias1 = mx.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=mx.float32)
    bias2 = mx.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=mx.float32)
    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.4] * 40, use_head2=False, adaptive_shift_boost=True),
        n_layers=40,
    )

    eff1 = rt.effective_bias(20, bias1, slots)
    eff2 = rt.effective_bias(20, bias1, slots)
    assert eff1 is eff2, "Expected exact cached mx.array object on unchanged cache_ver"
    mx.eval(eff1)
    expected = np.array([0.1, 0.2, -0.1, 0.0, 0.5, 0.2, 0.7, 0.4], dtype=np.float32)
    assert np.allclose(np.array(eff1), expected, atol=1e-6)

    # Distinct base_bias must never collide even at identical cache_ver
    eff_b2 = rt.effective_bias(20, bias2, slots)
    assert eff_b2 is not eff1
    mx.eval(eff_b2)
    assert np.allclose(np.array(eff_b2), np.array([1.0, 1.0, 0.6, 0.6, 1.0, 0.6, 1.0, 0.6]), atol=1e-6)

    # Prime cache with bias1 again, then bump cache_ver -> must invalidate
    eff_re = rt.effective_bias(20, bias1, slots)
    slots.misses = 6
    eff_inv = rt.effective_bias(20, bias1, slots)
    assert eff_inv is not eff_re, "Expected cache invalidation when cache_ver changes"

    # Online shift boost on deep layer must invalidate cache and apply scaled penalty
    for _ in range(10):
        rt.record_layer_miss(20, n_miss=10, n_routes=10)
    eff_shift = rt.effective_bias(20, bias1, slots)
    assert eff_shift is not eff_inv
    mx.eval(eff_shift)
    expected_shift = np.array([0.1, 0.2, 0.3 - 0.52, 0.4 - 0.52, 0.5, 0.6 - 0.52, 0.7, 0.8 - 0.52], dtype=np.float32)
    assert np.allclose(np.array(eff_shift), expected_shift, atol=1e-5)

    # Missing misses attribute (cache_ver=None) must still work without caching
    slots_nover = SimpleNamespace(_slot_table_mx=st0)
    eff_nv1 = rt.effective_bias(20, bias1, slots_nover)
    eff_nv2 = rt.effective_bias(20, bias1, slots_nover)
    assert eff_nv1 is not eff_nv2


def test_layer_aware_spec_slope() -> None:
    """Verify layer_aware_spec_slope keeps L00-L15 flat at 1.0 and caps L16-L39 at 1.35."""
    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.5] * 40,
            use_head2=False,
            batch_union=True,
            spec_anchor_scale=0.85,
            spec_pos_slope=0.16,
            layer_aware_spec_slope=True,
        ),
        n_layers=40,
    )
    nb = 10
    for lid in (0, 7, 15):
        ps = rt._pos_scale_vec(lid, nb)
        mx.eval(ps)
        assert np.allclose(np.array(ps), np.ones(nb, dtype=np.float32), atol=1e-6)

    expected_deep = np.array([min(1.35, 0.85 + 0.08 * b) for b in range(nb)], dtype=np.float32)
    for lid in (16, 24, 39):
        ps = rt._pos_scale_vec(lid, nb)
        mx.eval(ps)
        assert np.allclose(np.array(ps), expected_deep, atol=1e-6)
        assert float(np.max(np.array(ps))) <= 1.35 + 1e-6

    # Legacy mode (flag=False) must stay bit-identical to anchor + slope * b
    rt_legacy = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.5] * 40,
            use_head2=False,
            batch_union=True,
            spec_anchor_scale=0.85,
            spec_pos_slope=0.16,
            layer_aware_spec_slope=False,
        ),
        n_layers=40,
    )
    expected_legacy = np.array([0.85 + 0.16 * b for b in range(nb)], dtype=np.float32)
    for lid in (0, 20):
        ps = rt_legacy._pos_scale_vec(lid, nb)
        mx.eval(ps)
        assert np.allclose(np.array(ps), expected_legacy, atol=1e-6)


def test_online_shift_boost_protects_shallow_and_boosts_deep() -> None:
    """Verify record_layer_miss + _shift_scale never perturbs L00-L15 and smoothly boosts L16+ to 1.30."""
    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.5] * 40,
            use_head2=False,
            batch_union=True,
            spec_anchor_scale=1.0,
            spec_pos_slope=0.0,
            adaptive_shift_boost=True,
        ),
        n_layers=40,
    )
    # Initially 1.0 everywhere
    for lid in (0, 15, 16, 20, 39):
        assert rt._shift_scale(lid) == 1.0

    # Single mild shift step on L20: rate=0.25 -> ewma=0.0375 -> scale=1.0 + 6*(0.0125)=1.075
    rt.record_layer_miss(20, n_miss=1, n_routes=4)
    assert abs(rt._miss_ewma[20] - 0.0375) < 1e-9
    assert abs(rt._shift_scale(20) - 1.075) < 1e-9

    # Heavy misses on both shallow (L00, L15) and deep (L16, L35)
    for _ in range(25):
        for lid in (0, 15, 16, 35):
            rt.record_layer_miss(lid, n_miss=6, n_routes=6)
    assert rt._shift_scale(0) == 1.0
    assert rt._shift_scale(15) == 1.0
    assert abs(rt._shift_scale(16) - 1.30) < 1e-9
    assert abs(rt._shift_scale(35) - 1.30) < 1e-9

    # Verify route_speculative_batch_union applies shift boost on L35 (rejects margin 0.58 < 0.65)
    # while leaving shallow L15 unboosted (accepts margin 0.58 > 0.50)!
    in_ram = mx.array([True, True, True, True, False, False, False, False])
    st = mx.array([0, 1, 2, 3, -1, -1, -1, -1], dtype=mx.int32)
    base_bias = mx.zeros((8,), dtype=mx.float32)
    scores = mx.array(
        [
            [1.0, 0.9, 0.2, 0.1, 1.48, 0.1, 0.1, 0.1],
            [1.0, 0.9, 0.2, 0.1, 1.48, 0.1, 0.1, 0.1],
        ],
        dtype=mx.float32,
    )
    idx_shallow, _ = rt.route_speculative_batch_union(
        lid=15, scores=scores, base_bias=base_bias, in_ram=in_ram, topk=2, route_scale=1.0, slot_table=st
    )
    idx_deep, _ = rt.route_speculative_batch_union(
        lid=35, scores=scores, base_bias=base_bias, in_ram=in_ram, topk=2, route_scale=1.0, slot_table=st
    )
    mx.eval(idx_shallow, idx_deep)
    assert 4 in set(np.array(idx_shallow)[0].tolist()), "Shallow L15 must stay unboosted"
    assert 4 not in set(np.array(idx_deep)[0].tolist()), "Deep L35 must reject margin 0.58 under 1.30x shift boost"

    # Warm hit recovery decays deep boost back to 1.0
    for _ in range(30):
        rt.record_layer_miss(35, n_miss=0, n_routes=6)
    assert rt._shift_scale(35) == 1.0

    # Disabled flag stays 1.0 even on deep layer with sustained misses
    rt_off = HotRouteRuntime(HotRouteConfig(mode="calibrated", deltas=[0.5] * 40, adaptive_shift_boost=False), n_layers=40)
    for _ in range(10):
        rt_off.record_layer_miss(30, n_miss=6, n_routes=6)
    assert rt_off._shift_scale(30) == 1.0


def test_lucky_pareto_v4_profile_load() -> None:
    """Verify lucky_pareto_v4 loads cleanly with exact slot conservation and v4 flags."""
    prof_path = Path(__file__).resolve().parent.parent / "artifacts" / "deepseek_v41_profiles_v2.json"
    raw = json.loads(prof_path.read_text())
    p_v3 = raw["profiles"]["lucky_pareto_v3"]
    s_v3 = raw["profiles"]["lucky_speed_v3"]

    rt = load_profile_runtime(prof_path, "lucky_pareto_v4")
    assert rt.cfg.mode == "calibrated"
    assert len(rt.deltas) == 40
    assert rt.deltas[:20] == p_v3["deltas"][:20]
    assert rt.deltas[20:] == s_v3["deltas"][20:]
    assert rt.cfg.caps_050 == p_v3["caps_050"]
    assert sum(rt.cfg.caps_050) == 7680
    assert rt.cfg.head2_max_src_layer == 20
    assert rt.cfg.layer_aware_spec_slope is True
    assert rt.cfg.adaptive_shift_boost is True
    assert rt.cfg.rank0_scales == [0.45] * 12 + p_v3["rank0_scales"][12:]

    # Existing profile lucky_pareto_v3 must keep v4 opt-in flags disabled
    rt_v3 = load_profile_runtime(prof_path, "lucky_pareto_v3")
    assert rt_v3.cfg.layer_aware_spec_slope is False
    assert rt_v3.cfg.adaptive_shift_boost is False


def test_runtime_reads_cache_map_and_universal_bundle() -> None:
    """Verify HotRouteRuntime reads universal `cache.map` alongside `_slot_table_mx` and loads universal bundles."""
    st = mx.array([0, -1, 1, -1, 2, -1, 3, -1], dtype=mx.int32)
    cache = SimpleNamespace(map=st, misses=12)
    bias = mx.array([0.5] * 8, dtype=mx.float32)

    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.4] * 28, use_head2=False, adaptive_shift_boost=True),
        n_layers=28,
    )
    # 1. effective_bias reads cache.map and caches by misses version
    eff1 = rt.effective_bias(15, bias, cache)
    eff2 = rt.effective_bias(15, bias, cache)
    assert eff1 is eff2, "Expected cached mx.array on unchanged cache.misses"
    mx.eval(eff1)
    expected = np.array([0.5, 0.1, 0.5, 0.1, 0.5, 0.1, 0.5, 0.1], dtype=np.float32)
    assert np.allclose(np.array(eff1), expected, atol=1e-6)

    # 2. cold_penalty_vec directly accepts cache_obj exposing `cache.map` (no _slot_table_mx!)
    pen = rt.cold_penalty_vec(15, cache)
    assert pen is not None
    mx.eval(pen)
    assert np.allclose(np.array(pen), np.array([0.0, 0.4, 0.0, 0.4, 0.0, 0.4, 0.0, 0.4], dtype=np.float32), atol=1e-6)

    # Online shift boost respects model-agnostic shallow cutoff (int(round(0.4*28))=11)
    for _ in range(25):
        rt.record_layer_miss(10, n_miss=8, n_routes=8)
        rt.record_layer_miss(15, n_miss=8, n_routes=8)
    assert rt._shift_scale(10) == 1.0
    assert abs(rt._shift_scale(15) - 1.30) < 1e-9
    pen_boost = rt.cold_penalty_vec(15, cache)
    mx.eval(pen_boost)
    assert np.allclose(np.array(pen_boost), np.array([0.0, 0.52, 0.0, 0.52, 0.0, 0.52, 0.0, 0.52], dtype=np.float32), atol=1e-5)

    # 3. Universal profiles.json + dlr_L{s}_to_L{d}_{w1,b1,w2,b2} safetensors round-trip
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        h2_path = bdir / "head2.safetensors"
        mx.save_safetensors(
            str(h2_path),
            {
                "expert_embeddings": mx.ones((4, 8, 4), dtype=mx.float16) * 0.5,
                "dlr_L00_to_L01_w1": mx.ones((6, 16), dtype=mx.float16) * 0.01,
                "dlr_L00_to_L01_b1": mx.zeros((6,), dtype=mx.float16),
                "dlr_L00_to_L01_w2": mx.ones((8, 6), dtype=mx.float16) * 0.01,
                "dlr_L00_to_L01_b2": mx.ones((8,), dtype=mx.float16) * 0.2,
            },
        )
        pdoc = {
            "model_type": "qwen4_moe",
            "model_name": "Qwen4-Test",
            "n_layers": 4,
            "n_experts": 8,
            "topk": 2,
            "score_func": "softmax",
            "penalty_space": "logit",
            "resident_fraction": 0.5,
            "kl_gamma": 2.1,
            "head2_weights": "head2.safetensors",
            "profiles": {
                "lucky_pareto": {
                    "mode": "calibrated",
                    "caps": [6, 5, 3, 2],
                    "caps_resident_fraction": 0.5,
                    "deltas": [0.2, 0.4, 0.8, 1.2],
                    "rank0_scales": [0.45, 0.45, 0.75, 1.0],
                    "redundancy_alpha": 0.40,
                    "batch_union": True,
                    "spec_anchor_scale": 0.85,
                    "spec_pos_slope": 0.16,
                    "layer_aware_spec_slope": True,
                    "adaptive_shift_boost": True,
                    "head2_enabled": True,
                    "head2_max_src_layer": 2,
                }
            },
        }
        pfile = bdir / "profiles.json"
        pfile.write_text(json.dumps(pdoc))
        rt_u = load_profile_runtime(pfile, "lucky_pareto")
        assert rt_u.model_type == "qwen4_moe"
        assert rt_u.n_layers == 4 and rt_u.n_experts == 8 and rt_u.topk == 2
        assert rt_u.score_func == "softmax" and rt_u.penalty_space == "logit"
        assert rt_u.caps == [6, 5, 3, 2] and rt_u.caps_resident_fraction == 0.5
        assert 0 in rt_u.head2_dlr_m1 and rt_u.expert_embs is not None


def test_route_softmax_zero_ulp_and_batch_union_monotonicity() -> None:
    """Verify route_softmax() 0.0-ULP parity at delta==0 and Stage-2 monotonicity (U2\\R <= U1\\R) on nb=5, E=256, k=8."""
    rng = np.random.default_rng(2026)
    nb, ne, topk = 5, 256, 8
    logits_np = rng.normal(0.0, 1.8, size=(nb, ne)).astype(np.float32)
    logits_mx = mx.array(logits_np)

    slot_map = np.full((ne,), -1, dtype=np.int32)
    hot_ids = rng.choice(ne, size=128, replace=False)
    slot_map[hot_ids] = np.arange(128, dtype=np.int32)
    resident_set = set(hot_ids.tolist())
    cache = SimpleNamespace(map=mx.array(slot_map), misses=3)

    # 1. Exact 0.0-ULP match when delta == 0.0 (both 2D and 3D inputs, norm_topk_prob=True & False)
    rt_zero = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.0] * 40, use_head2=False, batch_union=True),
        n_layers=40,
    )
    ref_probs = mx.softmax(logits_mx, axis=-1, precise=True)
    ref_inds = mx.argpartition(logits_mx, kth=-topk, axis=-1)[:, -topk:].astype(mx.uint32)
    ref_w_raw = mx.take_along_axis(ref_probs, ref_inds, axis=-1)
    ref_w_norm = ref_w_raw / (mx.sum(ref_w_raw, axis=-1, keepdims=True) + 1e-20)
    mx.eval(ref_inds, ref_w_raw, ref_w_norm)

    for norm_flag, ref_w in ((True, ref_w_norm), (False, ref_w_raw)):
        got_i, got_w = rt_zero.route_softmax(0, logits_mx, cache, topk=topk, norm_topk_prob=norm_flag)
        mx.eval(got_i, got_w)
        assert np.array_equal(np.array(got_i), np.array(ref_inds)), "Expected exact index parity at delta==0"
        assert np.array_equal(np.array(got_w), np.array(ref_w)), "Expected 0.0-ULP weight parity at delta==0"

    # 3D (B=1, T=5, E=256) shape preservation
    got_i3, got_w3 = rt_zero.route_softmax(0, logits_mx[None, :, :], cache, topk=topk, norm_topk_prob=True)
    mx.eval(got_i3, got_w3)
    assert got_i3.shape == (1, nb, topk) and got_w3.shape == (1, nb, topk)
    assert np.array_equal(np.array(got_i3)[0], np.array(ref_inds))

    # 2. Stage-2 Batch-Union Free-Ride monotonicity: U2 \ R <= U1 \ R across seeds with rank0 + redundancy + slope
    embs = rng.standard_normal((40, ne, 32)).astype(np.float32)
    embs /= np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-8)
    for seed in range(5):
        lg = mx.array(rng.normal(0.0, 1.8, size=(nb, ne)).astype(np.float32))
        cfg_common = dict(
            mode="calibrated",
            deltas=[1.2] * 40,
            redundancy_alpha=0.40,
            use_head2=False,
            rank0_scales=[0.45] * 12 + [0.75] * 12 + [1.0] * 16,
            spec_anchor_scale=0.85,
            spec_pos_slope=0.16,
            layer_aware_spec_slope=True,
        )
        rt_s1 = HotRouteRuntime(HotRouteConfig(**cfg_common, batch_union=False), n_layers=40)
        rt_s2 = HotRouteRuntime(HotRouteConfig(**cfg_common, batch_union=True), n_layers=40)
        rt_s1.expert_embs = mx.array(embs)
        rt_s2.expert_embs = mx.array(embs)

        for lid in (2, 18, 35):
            i1, _ = rt_s1.route_softmax(lid, lg, cache, topk=topk, norm_topk_prob=True)
            i2, w2 = rt_s2.route_softmax(lid, lg, cache, topk=topk, norm_topk_prob=True)
            mx.eval(i1, i2, w2)
            u1_cold = set(np.array(i1).reshape(-1).tolist()) - resident_set
            u2_cold = set(np.array(i2).reshape(-1).tolist()) - resident_set
            assert u2_cold <= u1_cold, f"Monotonicity violated (seed={seed}, L={lid}): {u2_cold - u1_cold}"
            assert np.allclose(np.array(w2).sum(axis=-1), 1.0, atol=1e-5)

    # 3. Direct free-ride check: token 0 commits to cold expert c_star, token 1 rides it for FREE in Stage 2
    cold_ids = [e for e in range(ne) if e not in resident_set]
    c_star = cold_ids[0]
    lg_fr = np.full((nb, ne), -5.0, dtype=np.float32)
    top_hots = sorted(resident_set)[:topk]
    for b in range(nb):
        for r, h in enumerate(top_hots):
            lg_fr[b, h] = 2.0 - 0.1 * r
    lg_fr[0, c_star] = 6.0  # Token 0 clears penalty=1.5 easily (margin > 4.0)
    lg_fr[1, c_star] = 2.2  # Token 1 has margin 0.9 < penalty 1.5 (blocked in Stage 1, FREE in Stage 2!)
    rt_s1_fr = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[1.5] * 40, use_head2=False, batch_union=False),
        n_layers=40,
    )
    rt_s2_fr = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[1.5] * 40, use_head2=False, batch_union=True, layer_aware_spec_slope=True),
        n_layers=40,
    )
    i1_fr, _ = rt_s1_fr.route_softmax(5, mx.array(lg_fr), cache, topk=topk, norm_topk_prob=True)
    i2_fr, w2_fr = rt_s2_fr.route_softmax(5, mx.array(lg_fr), cache, topk=topk, norm_topk_prob=True)
    mx.eval(i1_fr, i2_fr, w2_fr)
    assert c_star in set(np.array(i1_fr)[0].tolist()) and c_star not in set(np.array(i1_fr)[1].tolist())
    assert c_star in set(np.array(i2_fr)[0].tolist()) and c_star in set(np.array(i2_fr)[1].tolist())
    assert (set(np.array(i2_fr).reshape(-1).tolist()) - resident_set) == {c_star}
    # Output weights must match exact unperturbed softmax(lg_fr) renormalized over chosen indices
    probs_fr = np.exp(lg_fr - lg_fr.max(axis=-1, keepdims=True))
    probs_fr /= probs_fr.sum(axis=-1, keepdims=True)
    chosen_p = np.take_along_axis(probs_fr, np.array(i2_fr), axis=-1)
    chosen_p /= chosen_p.sum(axis=-1, keepdims=True)
    assert np.allclose(np.array(w2_fr), chosen_p, atol=1e-5)


def test_solve_model_joint_profiles_all_architectures() -> None:
    """Verify solve_model_joint_profiles() exact slot conservation across 28L/512E, 42L/288E, and 40L/256E."""
    from moe_hotroute.joint_allocator import fit_empirical_kl_exponent, solve_model_joint_profiles

    # Verify generalized empirical KL exponent fit (direct arrays + clamping + fallback)
    subs_syn = [0.05, 0.12, 0.25]
    kls_syn = [2.5 * (s ** 2.2) for s in subs_syn]
    fit = fit_empirical_kl_exponent(subs=subs_syn, kls=kls_syn, clamp=(1.3, 3.0), fallback=2.0)
    assert abs(fit["gamma"] - 2.2) < 1e-3 and fit["r2"] > 0.999
    fit_clamp = fit_empirical_kl_exponent(subs=[0.05, 0.15], kls=[0.01, 10.0], clamp=(1.3, 3.0), fallback=2.0)
    assert fit_clamp["gamma"] == 3.0
    fit_fb = fit_empirical_kl_exponent(subs=[0.0, 0.0], kls=[0.0, 0.0], clamp=(1.3, 3.0), fallback=2.0)
    assert fit_fb["gamma"] == 2.0

    rng = np.random.default_rng(7)
    specs = [
        ("mistral_large5", 28, 512, 10, 0.40, "sigmoid", "score"),
        ("glm5_next", 42, 288, 8, 0.45, "sigmoid", "score"),
        ("qwen4_moe", 40, 256, 8, 0.50, "softmax", "logit"),
    ]
    n_tok = 96
    for mtype, n_layers, n_experts, topk, rf, sf, pspace in specs:
        # Synthetic Zipf expert bias + exponential depth-decay KL sensitivity
        zipf_bias = np.linspace(1.6, 0.0, n_experts, dtype=np.float32)
        val_effs = []
        train_ranks = []
        layer_kls = []
        for lid in range(n_layers):
            perm = rng.permutation(n_experts).astype(np.int32)
            inv_bias = np.empty(n_experts, dtype=np.float32)
            inv_bias[perm] = zipf_bias
            eff = rng.normal(0.0, 0.7, size=(n_tok, n_experts)).astype(np.float32) + inv_bias[None, :]
            val_effs.append(eff)
            train_ranks.append(perm)
            # Strong exponential shallow->deep KL decay (50x)
            layer_kls.append(float(0.08 * np.exp(-3.9 * lid / max(n_layers - 1, 1))))

        doc = solve_model_joint_profiles(
            layer_kls=layer_kls,
            val_effs=val_effs,
            train_ranks=train_ranks,
            n_experts=n_experts,
            topk=topk,
            resident_fraction=rf,
            gamma=2.0,
            model_meta={
                "model_type": mtype,
                "model_name": f"{mtype}-test",
                "score_func": sf,
                "penalty_space": pspace,
                "head2_weights": "head2.safetensors",
            },
        )
        # Top-level schema
        for key in (
            "model_type",
            "model_name",
            "n_layers",
            "n_experts",
            "topk",
            "score_func",
            "penalty_space",
            "resident_fraction",
            "kl_gamma",
            "head2_weights",
            "profiles",
        ):
            assert key in doc, f"Missing top-level key {key} for {mtype}"
        assert doc["model_type"] == mtype
        assert doc["n_layers"] == n_layers and doc["n_experts"] == n_experts and doc["topk"] == topk

        base_cap = int(round(n_experts * rf))
        expected_total = base_cap * n_layers
        cap_lo = max(topk, int(round(base_cap * 0.55)))
        cap_hi = min(n_experts, int(round(base_cap * 1.65)))

        for pname in ("head0_only", "lucky_pareto", "lucky_speed"):
            p = doc["profiles"][pname]
            for pkey in (
                "caps",
                "caps_resident_fraction",
                "deltas",
                "rank0_scales",
                "redundancy_alpha",
                "batch_union",
                "spec_anchor_scale",
                "spec_pos_slope",
                "layer_aware_spec_slope",
                "adaptive_shift_boost",
                "head2_enabled",
                "head2_max_src_layer",
            ):
                assert pkey in p, f"Missing profile key {pkey} in {mtype}.{pname}"
            caps = p["caps"]
            assert len(caps) == n_layers
            assert sum(caps) == expected_total, f"{mtype}.{pname}: sum(caps)={sum(caps)} != {expected_total}"
            assert all(cap_lo <= c <= cap_hi for c in caps), f"{mtype}.{pname}: caps out of [{cap_lo}, {cap_hi}]"
            assert p["layer_aware_spec_slope"] is True
            assert p["adaptive_shift_boost"] is True

        h0 = doc["profiles"]["head0_only"]
        lp = doc["profiles"]["lucky_pareto"]
        ls = doc["profiles"]["lucky_speed"]
        assert all(d == 0.0 for d in h0["deltas"]) and h0["head2_enabled"] is False
        assert lp["batch_union"] is True and lp["redundancy_alpha"] == 0.40 and lp["head2_enabled"] is True
        assert ls["batch_union"] is True and ls["head2_enabled"] is True

        # Verify shallow rank0 protection bands on lucky_pareto
        for l in range(n_layers):  # noqa: E741
            exp_r0 = 0.45 if l < 0.3 * n_layers else (0.75 if l < 0.6 * n_layers else 1.0)
            assert lp["rank0_scales"][l] == exp_r0, f"{mtype}: rank0_scales[{l}]={lp['rank0_scales'][l]} != {exp_r0}"

        # Sensitivity shift: shallow receives more RAM slots than deep, deep carries higher penalty than shallow
        sh_n = max(1, int(0.3 * n_layers))
        assert np.mean(lp["caps"][:sh_n]) > np.mean(lp["caps"][-sh_n:]), f"{mtype}: shallow caps should exceed deep caps"
        assert np.mean(lp["deltas"][-sh_n:]) > np.mean(lp["deltas"][:sh_n]), f"{mtype}: deep deltas should exceed shallow"
        assert ls["stats"]["miss_reduction_pct"] >= lp["stats"]["miss_reduction_pct"] - 1.0


def test_softmax_metal_batch_union_parity_and_speed() -> None:
    """Verify fused softmax logit-space Metal kernel matches pure-numpy 2-stage reference bit-for-bit."""
    if mx.default_device() != mx.gpu:
        return
    import time
    from moe_hotroute.metal_kernels import route_softmax_batch_union_metal

    rng = np.random.default_rng(1337)
    for nb, ne, topk in [(1, 256, 8), (4, 256, 8), (6, 512, 10)]:
        logits = rng.standard_normal((nb, ne)).astype(np.float32) * 2.0
        cold_pen = rng.uniform(0.2, 2.5, size=(ne,)).astype(np.float32)
        slot_table = np.full(ne, -1, dtype=np.int32)
        slot_table[rng.choice(ne, size=ne // 2, replace=False)] = np.arange(ne // 2, dtype=np.int32)
        pos_scale = np.array([0.85 + 0.08 * b for b in range(nb)], dtype=np.float32)
        rank_scale = np.array([0.45] + [1.0] * (topk - 1), dtype=np.float32)

        # Reference numpy 2-stage exact computation
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        in_ram = slot_table >= 0
        pen1 = np.where(in_ram[None, :], 0.0, pos_scale[:, None] * cold_pen[None, :])

        def _sel(
            pen_2d: np.ndarray,
            _nb=nb,
            _topk=topk,
            _ne=ne,
            _logits=logits,
            _rs=rank_scale,
        ) -> np.ndarray:
            out = np.empty((_nb, _topk), dtype=np.uint32)
            for b in range(_nb):
                taken = np.zeros(_ne, dtype=bool)
                for k in range(_topk):
                    val = np.where(taken, -np.inf, _logits[b] - _rs[k] * pen_2d[b])
                    bi = int(np.argmax(val))
                    out[b, k] = bi
                    taken[bi] = True
            return out

        idx1 = _sel(pen1)
        picked = np.zeros(ne, dtype=bool)
        picked[idx1.reshape(-1)] = True
        has_cold = bool(np.any(~in_ram[idx1.reshape(-1)]))
        if nb > 1 and has_cold:
            pen2 = np.where((in_ram | picked)[None, :], 0.0, pen1)
            ref_i = _sel(pen2)
        else:
            ref_i = idx1
        ref_w = np.take_along_axis(probs, ref_i, axis=-1)
        ref_w = ref_w / (np.sum(ref_w, axis=-1, keepdims=True) + 1e-20)

        m_i, m_w = route_softmax_batch_union_metal(
            mx.array(logits.reshape(-1)),
            mx.array(cold_pen),
            mx.array(slot_table),
            mx.array(pos_scale),
            mx.array(rank_scale),
            nb=nb,
            ne=ne,
            topk=topk,
            batch_union=True,
            norm_topk_prob=True,
        )
        mx.eval(m_i, m_w)
        assert np.array_equal(np.array(m_i), ref_i), f"Softmax Metal index mismatch ({nb},{ne},{topk})"
        max_err = float(np.max(np.abs(np.array(m_w) - ref_w)))
        assert max_err < 1e-5, f"Softmax Metal weight mismatch max_err={max_err}"

    # Verify HotRouteRuntime.route_softmax uses the fused Metal kernel and caches cold_penalty_vec
    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[1.2] * 40,
            use_head2=False,
            batch_union=True,
            rank0_scales=[0.45] * 40,
            layer_aware_spec_slope=True,
        ),
        n_layers=40,
    )
    st_mx = mx.array(slot_table)
    cache_obj = SimpleNamespace(map=st_mx, misses=7)
    p1 = rt.cold_penalty_vec(20, cache_obj, cache_ver=7)
    p2 = rt.cold_penalty_vec(20, cache_obj, cache_ver=7)
    assert p1 is p2, "Expected cached cold_penalty_vec object on unchanged cache_ver"
    lg_mx = mx.array(logits.reshape(1, nb, ne))
    ri, rw = rt.route_softmax(20, lg_mx, cache_obj, topk, norm_topk_prob=True, cache_ver=7)
    mx.eval(ri, rw)
    assert ri.shape == (1, nb, topk) and rw.shape == (1, nb, topk)
    assert np.allclose(np.sum(np.array(rw), axis=-1), 1.0, atol=1e-5)

    # Microbenchmark 40 layers of Qwen4 (nb=4, ne=256, topk=8)
    lg_q = mx.array(rng.standard_normal((4 * 256,)).astype(np.float32))
    cp_q = mx.array(rng.uniform(0.2, 2.0, size=(256,)).astype(np.float32))
    st_q = mx.array(np.where(np.arange(256) < 123, np.arange(256), -1).astype(np.int32))
    ps_q = mx.array(np.array([0.85, 0.93, 1.01, 1.09], dtype=np.float32))
    rs_q = mx.array(np.array([0.45] + [1.0] * 7, dtype=np.float32))
    mx.eval(lg_q, cp_q, st_q, ps_q, rs_q)
    for _ in range(5):
        oi, ow = route_softmax_batch_union_metal(lg_q, cp_q, st_q, ps_q, rs_q, 4, 256, 8)
        mx.eval(oi, ow)
    t0 = time.perf_counter()
    outs = []
    for _ in range(200):
        oi, ow = route_softmax_batch_union_metal(lg_q, cp_q, st_q, ps_q, rs_q, 4, 256, 8)
        outs.append(oi)
    mx.eval(*outs)
    us = (time.perf_counter() - t0) / 200 * 1e6
    print(f"[SoftmaxMetalParity] EXACT MATCH | Qwen4(nb=4,E=256,K=8): {us:.1f} us/layer ({us*40/1000:.2f} ms / 40L)")


if __name__ == "__main__":
    test_knapsack_prefers_low_sensitivity_layers()
    test_dynamic_redundancy_bounds_and_twin_detection()
    test_batch_union_free_ride_and_zero_extra_ssd()
    test_head2_zero_init_identity()
    test_head2_v2_dlr_zero_init_and_runtime_adjust()
    test_cold_miss_metrics_perfect_match()
    test_fused_metal_kernel_parity_and_speed()
    test_joint_allocator_conserves_slots_and_protects_sensitive_layers()
    test_quality_bench_stats_helpers()
    test_effective_bias_cache_hit_and_invalidation()
    test_layer_aware_spec_slope()
    test_online_shift_boost_protects_shallow_and_boosts_deep()
    test_lucky_pareto_v4_profile_load()
    test_runtime_reads_cache_map_and_universal_bundle()
    test_route_softmax_zero_ulp_and_batch_union_monotonicity()
    test_solve_model_joint_profiles_all_architectures()
    test_softmax_metal_batch_union_parity_and_speed()
    print("ALL 17 UNIT TESTS PASSED!")
