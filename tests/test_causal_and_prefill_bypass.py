from __future__ import annotations

import numpy as np

from luckyroute._omlx_config import HotRouteConfig
from luckyroute._omlx_runtime import HotRouteRuntime
from luckyroute.metal_kernels import route_batch_union_metal, route_softmax_batch_union_metal
from luckyroute.solve_profiles import DEFAULT_KL_GAMMA


def test_default_kl_gamma() -> None:
    assert DEFAULT_KL_GAMMA == 2.361


def test_prefill_bypass_numpy_and_speculative_parity() -> None:
    rng = np.random.default_rng(42)
    nb, ne, topk = 32, 64, 4
    logits = rng.standard_normal((nb, ne)).astype(np.float32)

    cfg_bypass = HotRouteConfig(
        mode="calibrated",
        deltas=[0.8],
        batch_union=True,
        prefill_bypass_threshold=16,
    )
    cfg_nobypass = HotRouteConfig(
        mode="off",
        deltas=[0.0],
        batch_union=False,
        prefill_bypass_threshold=0,
    )

    rt_bypass = HotRouteRuntime(cfg_bypass, n_layers=1)
    rt_exact = HotRouteRuntime(cfg_nobypass, n_layers=1)
    slot_table = np.full((ne,), -1, dtype=np.int32)
    slot_table[:16] = np.arange(16, dtype=np.int32)

    idx_b, w_b = rt_bypass.route_softmax(0, logits, slot_table, topk=topk)
    idx_e, w_e = rt_exact.route_softmax(0, logits, slot_table, topk=topk)
    assert np.array_equal(idx_b, idx_e)
    assert np.allclose(w_b, w_e, atol=1e-6, rtol=1e-6)

    scores = rng.uniform(0.1, 2.0, size=(nb, ne)).astype(np.float32)
    bias = np.zeros((ne,), dtype=np.float32)
    in_ram = slot_table >= 0
    s_idx_b, s_w_b = rt_bypass.route_speculative_batch_union(
        0, scores, bias, in_ram, topk=topk, route_scale=2.5, slot_table=slot_table
    )
    s_idx_e, s_w_e = rt_exact.route_speculative_batch_union(
        0, scores, bias, in_ram, topk=topk, route_scale=2.5, slot_table=slot_table
    )
    assert s_idx_b.shape == s_idx_e.shape == (nb, topk)
    assert s_w_b.shape == s_w_e.shape == (nb, topk)
    assert np.allclose(s_w_b.sum(axis=-1), s_w_e.sum(axis=-1), atol=1e-5, rtol=1e-5)


def test_causal_batch_union_numpy_prefix_invariance() -> None:
    rng = np.random.default_rng(123)
    nb, ne, topk = 4, 32, 2
    logits_a = rng.standard_normal((nb, ne)).astype(np.float32)
    logits_b = logits_a.copy()
    logits_b[1:] = rng.standard_normal((nb - 1, ne)).astype(np.float32)

    slot_table = np.full((ne,), -1, dtype=np.int32)
    slot_table[:8] = np.arange(8, dtype=np.int32)

    cfg = HotRouteConfig(
        mode="calibrated",
        deltas=[1.5],
        batch_union=True,
        causal_batch_union=True,
        prefill_bypass_threshold=0,
    )
    rt = HotRouteRuntime(cfg, n_layers=1)
    idx_a, w_a = rt.route_softmax(0, logits_a, slot_table, topk=topk)
    idx_b, w_b = rt.route_softmax(0, logits_b, slot_table, topk=topk)
    assert np.array_equal(idx_a[0], idx_b[0])
    assert np.array_equal(w_a[0], w_b[0])


def test_causal_batch_union_metal_compile_and_parity() -> None:
    try:
        import mlx.core as mx
    except Exception:
        return
    if mx.default_device() != mx.gpu:
        return

    nb, ne, topk = 2, 16, 1
    slot_table_np = np.full((ne,), -1, dtype=np.int32)
    slot_table_np[:4] = np.arange(4, dtype=np.int32)
    slot_table = mx.array(slot_table_np)
    cold_pen = mx.full((ne,), 1.0, dtype=mx.float32)
    pos_scale = mx.ones((nb,), dtype=mx.float32)
    rank_scale = mx.ones((topk,), dtype=mx.float32)
    route_scale = mx.array([1.0], dtype=mx.float32)
    bias = mx.zeros((ne,), dtype=mx.float32)

    scores_a = np.full((nb, ne), 0.1, dtype=np.float32)
    scores_a[0, 0] = 0.5
    scores_a[0, 8] = 1.2
    scores_a[1, 1] = 0.5
    scores_a[1, 9] = 1.3

    scores_b = scores_a.copy()
    scores_b[1, 10] = 5.0

    idx_a_causal, w_a_causal = route_batch_union_metal(
        mx.array(scores_a.reshape(-1)),
        bias,
        cold_pen,
        slot_table,
        pos_scale,
        rank_scale,
        route_scale,
        nb=nb,
        ne=ne,
        topk=topk,
        causal_batch_union=True,
    )
    idx_b_causal, w_b_causal = route_batch_union_metal(
        mx.array(scores_b.reshape(-1)),
        bias,
        cold_pen,
        slot_table,
        pos_scale,
        rank_scale,
        route_scale,
        nb=nb,
        ne=ne,
        topk=topk,
        causal_batch_union=True,
    )
    mx.eval(idx_a_causal, w_a_causal, idx_b_causal, w_b_causal)

    assert np.array_equal(np.asarray(idx_a_causal)[0], np.asarray(idx_b_causal)[0])
    assert np.allclose(np.asarray(w_a_causal)[0], np.asarray(w_b_causal)[0], atol=1e-6, rtol=1e-6)

    idx_a_noncausal, _ = route_batch_union_metal(
        mx.array(scores_a.reshape(-1)),
        bias,
        cold_pen,
        slot_table,
        pos_scale,
        rank_scale,
        route_scale,
        nb=nb,
        ne=ne,
        topk=topk,
        causal_batch_union=False,
    )
    mx.eval(idx_a_noncausal)
    assert idx_a_noncausal.shape == (nb, topk)

    logits_a = np.full((nb, ne), -5.0, dtype=np.float32)
    logits_a[0, 0] = 0.5
    logits_a[0, 8] = 1.2
    logits_a[1, 1] = 0.5
    logits_a[1, 9] = 1.3
    logits_b = logits_a.copy()
    logits_b[1, 10] = 6.0

    s_idx_a, s_w_a = route_softmax_batch_union_metal(
        mx.array(logits_a.reshape(-1)),
        cold_pen,
        slot_table,
        pos_scale,
        rank_scale,
        nb=nb,
        ne=ne,
        topk=topk,
        batch_union=True,
        norm_topk_prob=True,
        causal_batch_union=True,
    )
    s_idx_b, s_w_b = route_softmax_batch_union_metal(
        mx.array(logits_b.reshape(-1)),
        cold_pen,
        slot_table,
        pos_scale,
        rank_scale,
        nb=nb,
        ne=ne,
        topk=topk,
        batch_union=True,
        norm_topk_prob=True,
        causal_batch_union=True,
    )
    mx.eval(s_idx_a, s_w_a, s_idx_b, s_w_b)
    assert np.array_equal(np.asarray(s_idx_a)[0], np.asarray(s_idx_b)[0])
    assert np.allclose(np.asarray(s_w_a)[0], np.asarray(s_w_b)[0], atol=1e-6, rtol=1e-6)


def test_runtime_route_softmax_gpu_causal_invariance() -> None:
    try:
        import mlx.core as mx
    except Exception:
        return
    if mx.default_device() != mx.gpu:
        return

    nb, ne, topk = 2, 16, 1
    slot_table = mx.array(np.where(np.arange(ne) < 4, np.arange(ne), -1).astype(np.int32))
    cfg = HotRouteConfig(
        mode="calibrated",
        deltas=[1.5],
        batch_union=True,
        causal_batch_union=True,
        prefill_bypass_threshold=0,
    )
    rt = HotRouteRuntime(cfg, n_layers=1)

    logits_a = np.full((nb, ne), -5.0, dtype=np.float32)
    logits_a[0, 0] = 0.5
    logits_a[0, 8] = 1.2
    logits_a[1, 1] = 0.5
    logits_a[1, 9] = 1.3
    logits_b = logits_a.copy()
    logits_b[1, 10] = 6.0

    idx_a, w_a = rt.route_softmax(0, mx.array(logits_a), slot_table, topk=topk)
    idx_b, w_b = rt.route_softmax(0, mx.array(logits_b), slot_table, topk=topk)
    mx.eval(idx_a, w_a, idx_b, w_b)
    assert np.array_equal(np.asarray(idx_a)[0], np.asarray(idx_b)[0])
    assert np.allclose(np.asarray(w_a)[0], np.asarray(w_b)[0], atol=1e-6, rtol=1e-6)

