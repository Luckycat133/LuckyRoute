"""Unit, monkey-patch integration, and synthetic MLX/Metal tests for deep-layer top-k pruning."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from luckyroute.deep_pruning import (
    PRUNING_TIERS,
    DeepPruningConfig,
    get_pruning_stats,
    install_deep_pruning_patch,
    parse_stage_schedule,
    prune_topk_weights_mlx,
    prune_topk_weights_numpy,
    resolve_moe_layer_id,
    set_active_pruning_config,
    uninstall_deep_pruning_patch,
)
from scripts import eval_pruning_impact as epi


# ---------------------------------------------------------------------------
# 1. Config & Environment Variable Parsing (Safe Default OFF)
# ---------------------------------------------------------------------------


def test_default_env_is_strictly_off() -> None:
    cfg = DeepPruningConfig.from_env({})
    assert cfg.enabled is False
    for lid in range(40):
        assert cfg.k_for_layer(lid) == 6
        assert cfg.is_adaptive_layer(lid) is False


def test_explicit_disable_overrides_all_knobs() -> None:
    env = {
        "OMLX_LR_PRUNE_ENABLED": "0",
        "OMLX_LR_PRUNE_FROM_LAYER": "20",
        "OMLX_LR_PRUNE_K_DEEP": "4",
        "OMLX_LR_PRUNE_TIER": "aggressive",
        "OMLX_LR_PRUNE_MIN_WEIGHT_RATIO": "0.15",
    }
    cfg = DeepPruningConfig.from_env(env)
    assert cfg.enabled is False
    assert cfg.k_for_layer(39) == 6


def test_fixed_from_layer_and_k_deep() -> None:
    cfg = DeepPruningConfig.from_env(
        {"OMLX_LR_PRUNE_FROM_LAYER": "24", "OMLX_LR_PRUNE_K_DEEP": "4"}
    )
    assert cfg.enabled is True
    assert all(cfg.k_for_layer(l) == 6 for l in range(24))
    assert all(cfg.k_for_layer(l) == 4 for l in range(24, 40))


def test_two_stage_taper_schedule_parsing() -> None:
    stages = parse_stage_schedule("28:4, 20:5", base_topk=6)
    assert stages == ((20, 5), (28, 4))

    cfg = DeepPruningConfig.from_env({"OMLX_LR_PRUNE_SCHEDULE": "20:5,28:4"})
    assert cfg.enabled is True
    sched = cfg.schedule_by_layer(40)
    assert sched[:20] == [6] * 20
    assert sched[20:28] == [5] * 8
    assert sched[28:40] == [4] * 12


@pytest.mark.parametrize(
    ("tier", "expected_l15", "expected_l16", "expected_l20", "expected_l24", "expected_l28"),
    [
        ("conservative", 6, 6, 6, 6, 5),
        ("balanced", 6, 6, 6, 5, 5),
        ("moderate", 6, 6, 6, 4, 4),
        ("tapered", 6, 6, 5, 5, 4),
        ("aggressive", 6, 4, 4, 4, 4),
    ],
)
def test_canonical_five_tiers(
    tier: str,
    expected_l15: int,
    expected_l16: int,
    expected_l20: int,
    expected_l24: int,
    expected_l28: int,
) -> None:
    cfg = DeepPruningConfig.from_env({"OMLX_LR_PRUNE_TIER": tier})
    assert cfg.enabled is True
    assert cfg.k_for_layer(15) == expected_l15
    assert cfg.k_for_layer(16) == expected_l16
    assert cfg.k_for_layer(20) == expected_l20
    assert cfg.k_for_layer(24) == expected_l24
    assert cfg.k_for_layer(28) == expected_l28


def test_adaptive_weight_ratio_env_parsing() -> None:
    cfg = DeepPruningConfig.from_env(
        {
            "OMLX_LR_PRUNE_FROM_LAYER": "24",
            "OMLX_LR_PRUNE_K_DEEP": "4",
            "OMLX_LR_PRUNE_MIN_WEIGHT_RATIO": "0.18",
        }
    )
    assert cfg.enabled is True
    assert cfg.is_adaptive_layer(23) is False
    assert cfg.is_adaptive_layer(24) is True
    assert cfg.k_min_for_layer(24) == 4
    assert cfg.min_weight_ratio == pytest.approx(0.18)


def test_invalid_config_values_raise() -> None:
    with pytest.raises(ValueError):
        parse_stage_schedule("24:7", base_topk=6)
    with pytest.raises(ValueError):
        DeepPruningConfig.from_env({"OMLX_LR_PRUNE_MIN_WEIGHT_RATIO": "1.2"})
    with pytest.raises(ValueError):
        DeepPruningConfig.from_tier("nonexistent")


# ---------------------------------------------------------------------------
# 2. Exact Renormalization & Adaptive Tail Pruning (NumPy + MLX Parity)
# ---------------------------------------------------------------------------


def test_fixed_k_pruning_renormalizes_exact_route_scale() -> None:
    rng = np.random.default_rng(42)
    scores = rng.uniform(0.05, 1.5, size=(8, 384)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(384,)).astype(np.float32)

    idx6, w6, k6 = prune_topk_weights_numpy(scores, bias, topk=6, k_target=6, route_scale=2.5)
    idx4, w4, k4 = prune_topk_weights_numpy(scores, bias, topk=6, k_target=4, route_scale=2.5)

    assert k6 == 6 and k4 == 4
    assert idx4.shape == (8, 4) and w4.shape == (8, 4)
    # Top-4 indices must match prefix of exact Top-6
    np.testing.assert_array_equal(idx4, idx6[:, :4])
    # Renormalized weights must preserve exact route_scale sum
    np.testing.assert_allclose(w4.sum(axis=-1), np.full((8,), 2.5, dtype=np.float32), atol=1e-5)
    # Unbiased scores must determine relative proportions
    raw4 = np.take_along_axis(scores, idx4.astype(np.int64), axis=-1)
    expected_w4 = raw4 / (raw4.sum(axis=-1, keepdims=True) + 1e-20) * 2.5
    np.testing.assert_allclose(w4, expected_w4, atol=1e-5)


def test_adaptive_tail_pruning_compacts_and_renormalizes() -> None:
    # Construct a 3-token batch with controlled top-6 scores:
    #   token 0: peaked -> ranks 4,5 have ratio < 0.25 -> keeps 4
    #   token 1: medium -> rank 5 has ratio < 0.25, rank 4 >= 0.25 -> keeps 5
    #   token 2: peaked -> keeps 4
    # Expected batch dispatch width k_dispatch = max(4, 5, 4) = 5 (< 6 -> real Metal skip!)
    ne = 32
    scores = np.full((3, ne), 0.01, dtype=np.float32)
    scores[0, :6] = [1.00, 0.80, 0.60, 0.40, 0.15, 0.10]  # ratios: 1, .8, .6, .4, .15, .10 -> 4 kept
    scores[1, :6] = [1.00, 0.80, 0.60, 0.45, 0.30, 0.10]  # ratios: 1, .8, .6, .45, .30, .10 -> 5 kept
    scores[2, :6] = [1.00, 0.70, 0.50, 0.35, 0.08, 0.05]  # -> 4 kept

    idx, w, k_disp = prune_topk_weights_numpy(
        scores,
        bias=None,
        topk=6,
        k_target=6,
        route_scale=2.5,
        min_weight_ratio=0.25,
        k_min=4,
    )
    assert k_disp == 5
    assert idx.shape == (3, 5)
    # Token 0 & 2: slot 4 is padded to rank-0 (index 0) with exact weight 0.0
    assert idx[0, 4] == idx[0, 0] and w[0, 4] == 0.0
    assert idx[2, 4] == idx[2, 0] and w[2, 4] == 0.0
    # Token 1: all 5 slots active and positive
    assert np.all(w[1] > 0.0)
    # Every token's surviving weights sum to exact route_scale=2.5
    np.testing.assert_allclose(w.sum(axis=-1), np.full((3,), 2.5, dtype=np.float32), atol=1e-5)


def test_mlx_and_numpy_pruning_match_bit_close() -> None:
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(99)
    # Keep background experts small (< 0.15) so experts 0..3 dominate and 4,5 have ratio < 0.20
    scores_np = rng.uniform(0.01, 0.15, size=(8, 64)).astype(np.float32)
    scores_np[:, 0] = 3.0
    scores_np[:, 1] = 2.0
    scores_np[:, 2] = 1.5
    scores_np[:, 3] = 1.0
    scores_np[:, 4] = 0.2
    scores_np[:, 5] = 0.1
    bias_np = np.zeros((64,), dtype=np.float32)

    for ratio in (None, 0.20):
        k_tgt = 4 if ratio is None else 6
        idx_np, w_np, k_np = prune_topk_weights_numpy(
            scores_np, bias_np, topk=6, k_target=k_tgt, route_scale=2.5, min_weight_ratio=ratio, k_min=4
        )
        idx_mx, w_mx, k_mx = prune_topk_weights_mlx(
            mx, mx.array(scores_np), mx.array(bias_np), topk=6, k_target=k_tgt, route_scale=2.5, min_weight_ratio=ratio, k_min=4
        )
        mx.eval(idx_mx, w_mx)
        assert k_mx == k_np == 4
        np.testing.assert_array_equal(np.asarray(idx_mx), idx_np)
        np.testing.assert_allclose(np.asarray(w_mx), w_np, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Layer Resolution & oMLX 0.8.10rc1 Monkey-Patch Hook Behavior
# ---------------------------------------------------------------------------


def test_resolve_moe_layer_id_variants() -> None:
    assert resolve_moe_layer_id(SimpleNamespace(_lr_layer_id=27)) == 27
    assert resolve_moe_layer_id(SimpleNamespace(gate=SimpleNamespace(_hr_lid=19))) == 19
    offloaded_moe = SimpleNamespace(
        experts=SimpleNamespace(slots=SimpleNamespace(prefix="language_model.layers.34.ffn.experts"))
    )
    assert resolve_moe_layer_id(offloaded_moe) == 34
    assert resolve_moe_layer_id(SimpleNamespace()) is None


def test_patch_noop_when_disabled() -> None:
    mock_dm = SimpleNamespace(decode_moe_parts=lambda *a, **kw: None, fused_decode_moe=lambda *a, **kw: None)
    orig_parts = mock_dm.decode_moe_parts
    res = install_deep_pruning_patch(environ={}, decode_moe_mod=mock_dm, language_mod=None)
    assert res["installed"] is False
    assert res["enabled"] is False
    assert mock_dm.decode_moe_parts is orig_parts


def test_patch_dispatches_reduced_topk_on_deep_layers_and_preserves_prefill() -> None:
    mx = pytest.importorskip("mlx.core")

    observed_k: list[Tuple[int, int, int]] = []

    def fake_decode_moe_parts(moe, x, config, mma=None, xq=None, normed=None, own_xq=None, beside=()):
        lid = resolve_moe_layer_id(moe)
        k_used = int(config.n_activated_experts)
        nb = int(x.shape[0])
        observed_k.append((lid, nb, k_used))
        return mx.zeros_like(x), None, mx.zeros((nb, k_used), dtype=mx.int32), mx.ones((nb, k_used), dtype=mx.float32)

    def fake_fused_decode_moe(moe, x, config):
        lid = resolve_moe_layer_id(moe)
        k_used = int(config.n_activated_experts)
        observed_k.append((lid, 1, k_used))
        return mx.zeros_like(x), mx.zeros((k_used,), dtype=mx.int32), mx.ones((k_used,), dtype=mx.float32)

    class FakeGate:
        def __init__(self, c, layer):
            self._config = c

        def __call__(self, x, image_mask=None, sequence_start=False):
            nb = x.shape[0]
            k = self._config.n_activated_experts
            idx = mx.broadcast_to(mx.arange(k, dtype=mx.uint32)[None, :], (nb, k))
            w = mx.broadcast_to(mx.array([0.8, 0.6, 0.5, 0.4, 0.15, 0.05], dtype=mx.float32)[None, :k], (nb, k))
            return idx, w

    class FakeMoE:
        def __init__(self, c, layer=None):
            self.gate = FakeGate(c, layer)

    mock_dm = SimpleNamespace(decode_moe_parts=fake_decode_moe_parts, fused_decode_moe=fake_fused_decode_moe)
    mock_lm = SimpleNamespace(MoE=FakeMoE, Gate=FakeGate)

    cfg = DeepPruningConfig.from_tier("tapered", preserve_prefill=True, prefill_max_nb=16)
    get_pruning_stats().reset()
    try:
        status = install_deep_pruning_patch(cfg, decode_moe_mod=mock_dm, language_mod=mock_lm)
        assert status["installed"] is True and status["enabled"] is True

        base_cfg = SimpleNamespace(n_activated_experts=6, route_scale=2.5, norm_topk_prob=True)
        moe_l10 = FakeMoE(base_cfg, layer=10)
        moe_l24 = FakeMoE(base_cfg, layer=24)
        moe_l32 = FakeMoE(base_cfg, layer=32)

        # Decode verify NB=8: L10 -> 6, L24 -> 5, L32 -> 4
        x8 = mx.zeros((8, 16), dtype=mx.bfloat16)
        mock_dm.decode_moe_parts(moe_l10, x8, base_cfg)
        mock_dm.decode_moe_parts(moe_l24, x8, base_cfg)
        mock_dm.decode_moe_parts(moe_l32, x8, base_cfg)
        # Prefill NB=32 > 16: preserved at K=6 even on L32!
        x32 = mx.zeros((32, 16), dtype=mx.bfloat16)
        mock_dm.decode_moe_parts(moe_l32, x32, base_cfg)
        # Single-token NB=1 fused_decode_moe: L32 -> 4
        x1 = mx.zeros((1, 1, 16), dtype=mx.bfloat16)
        mock_dm.fused_decode_moe(moe_l32, x1, base_cfg)

        assert observed_k == [
            (10, 8, 6),
            (24, 8, 5),
            (32, 8, 4),
            (32, 32, 6),
            (32, 1, 4),
        ]

        # Gate.__call__ fallback path: prunes when n_tok <= 16 and renormalizes to route_scale=2.5
        idx_g, w_g = moe_l32.gate(x8)
        mx.eval(idx_g, w_g)
        assert idx_g.shape == (8, 4)
        np.testing.assert_allclose(np.asarray(w_g).sum(axis=-1), np.full((8,), 2.5, dtype=np.float32), atol=1e-5)

        # Gate.__call__ with preserve_prefill=False prunes long teacher-forcing chunks too
        set_active_pruning_config(DeepPruningConfig.from_tier("moderate", preserve_prefill=False))
        idx_tf, w_tf = moe_l24.gate(x32)
        mx.eval(idx_tf, w_tf)
        assert idx_tf.shape == (32, 4)

        snap = get_pruning_stats().snapshot()
        assert snap["pruned_calls"] >= 5
        assert snap["skipped_slots"] > 0
        assert 4 in snap["k_histogram"] and 5 in snap["k_histogram"]
    finally:
        uninstall_deep_pruning_patch()

    assert mock_dm.decode_moe_parts is fake_decode_moe_parts
    assert mock_dm.fused_decode_moe is fake_fused_decode_moe


# ---------------------------------------------------------------------------
# 4. Synthetic Small-Tensor Metal Kernel Dispatch Check (K=6, 5, 4)
# ---------------------------------------------------------------------------


def test_synthetic_metal_kernels_execute_for_k6_k5_k4() -> None:
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for Metal microbenchmark kernel test")

    # Small synthetic dimensions (DIM=512, INTER=256, CAP=16 -> < 2 MB VRAM, runs in < 0.2s)
    res = epi.run_synthetic_metal_microbench(
        dim=512,
        inter=256,
        capacity=16,
        batch_sizes=(8, 1),
        n_warmup=2,
        n_iters=4,
    )
    assert res["available"] is True
    for nb_str in ("8", "1"):
        cases = res["batches"][nb_str]["cases"]
        assert cases["k6_exact"]["topk_dispatched"] == 6
        assert cases["k5_metal_skip"]["topk_dispatched"] == 5
        assert cases["k4_metal_skip"]["topk_dispatched"] == 4
        for c in cases.values():
            assert c["median_ms"] > 0.0


def test_real_metal_decode_moe_fixed_and_adaptive_k_skip_parity() -> None:
    """End-to-end GPU test: install_deep_pruning_patch genuinely shrinks Metal TOPK template & matches K=4 output."""
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for real Metal kernel test")

    dim, inter, ne, nb = 512, 256, 16, 4
    mx.random.seed(11)
    w1 = mx.random.randint(0, 2**31 - 1, shape=(ne, inter, dim // 8), dtype=mx.uint32)
    s1 = mx.full((ne, inter, dim // 32), 120, dtype=mx.uint8)
    w3 = mx.random.randint(0, 2**31 - 1, shape=(ne, inter, dim // 8), dtype=mx.uint32)
    s3 = mx.full((ne, inter, dim // 32), 120, dtype=mx.uint8)
    w2 = mx.random.randint(0, 2**31 - 1, shape=(ne, dim, inter // 8), dtype=mx.uint32)
    s2 = mx.full((ne, dim, inter // 32), 120, dtype=mx.uint8)
    sw1 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss1 = mx.full((inter, dim // 32), 120, dtype=mx.uint8)
    sw3 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss3 = mx.full((inter, dim // 32), 120, dtype=mx.uint8)
    sw2 = mx.random.randint(0, 2**31 - 1, shape=(dim, inter // 4), dtype=mx.uint32)
    ss2 = mx.full((dim, inter // 32), 120, dtype=mx.uint8)
    x_bf16 = (mx.random.normal((nb, dim), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
    xq_f32 = x_bf16.astype(mx.float32).reshape(-1)
    lim = mx.array([7.0], dtype=mx.float32)

    # Peaked gate scores: experts 0..3 strong, 4..15 weak (< 0.15 * w0)
    sc_np = np.full((nb, ne), 0.05, dtype=np.float32)
    sc_np[:, 0] = 2.0
    sc_np[:, 1] = 1.6
    sc_np[:, 2] = 1.2
    sc_np[:, 3] = 0.9
    sc_np[:, 4] = 0.12
    sc_np[:, 5] = 0.08
    scores_mx = mx.array(sc_np.reshape(-1), dtype=mx.float32)
    bias_mx = mx.zeros((ne,), dtype=mx.float32)
    mx.eval(w1, s1, w3, s3, w2, s2, sw1, ss1, sw3, ss3, sw2, ss2, x_bf16, xq_f32, scores_mx, bias_mx, lim)

    up_k = mx.fast.metal_kernel(
        name="test_dp_up_nb",
        input_names=["in_slots", "in_w", "limit", "xq", "w1", "s1p", "w3", "s3p", "sw1", "ss1", "sw3", "ss3"],
        output_names=["hq", "hqs"],
        source=epi._BENCH_UP_NB_MMA,
        header=epi._BENCH_HEADER,
    )
    down_r = mx.fast.metal_kernel(
        name="test_dp_down_r",
        input_names=["hq", "idx", "w2", "s2p"],
        output_names=["partial"],
        source=epi._BENCH_DOWN_R_NB,
        header=epi._BENCH_HEADER,
    )
    down_s = mx.fast.metal_kernel(
        name="test_dp_down_s",
        input_names=["hqs", "partial", "sw2", "ss2"],
        output_names=["out"],
        source=epi._BENCH_DOWN_S_NB,
        header=epi._BENCH_HEADER,
    )

    dispatched_topks: list[int] = []

    def real_metal_decode_moe_parts(moe, x, config, mma=None, xq=None, normed=None, own_xq=None, beside=()):
        k_val = int(config.n_activated_experts)
        dispatched_topks.append(k_val)
        idx_2d, w_2d, _ = prune_topk_weights_mlx(
            mx, scores_mx.reshape(nb, ne), bias_mx, topk=k_val, k_target=k_val, route_scale=config.route_scale
        )
        sl = idx_2d.reshape(-1).astype(mx.int32)
        wf = w_2d.reshape(-1).astype(mx.float32)
        hq, hqs = up_k(
            inputs=[sl, wf, lim, xq_f32, w1, s1, w3, s3, sw1, ss1, sw3, ss3],
            template=[("TOPK", k_val), ("DIM", dim), ("INTER", inter), ("NB", nb), ("USE_MMA", 1)],
            grid=((nb * k_val + 1) * 256, inter // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(nb * k_val * inter,), (nb * inter,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        partial = down_r(
            inputs=[hq, sl, w2, s2],
            template=[("TOPK", k_val), ("DIM", dim), ("INTER", inter)],
            grid=(nb * k_val * 32, dim // 4, 1),
            threadgroup=(k_val * 32, 1, 1),
            output_shapes=[(nb * dim,)],
            output_dtypes=[mx.float32],
        )[0]
        out = down_s(
            inputs=[hqs, partial, sw2, ss2],
            template=[("DIM", dim), ("INTER", inter), ("NB", nb), ("USE_MMA", 1)],
            grid=(dim // 8 * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(nb, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out, None, idx_2d, w_2d

    base_cfg = SimpleNamespace(
        dim=dim, moe_inter_dim=inter, n_routed_experts=ne, n_activated_experts=6,
        route_scale=2.5, swiglu_limit=7.0, norm_topk_prob=True,
    )
    direct_k4_cfg = SimpleNamespace(**{**base_cfg.__dict__, "n_activated_experts": 4})
    moe_deep = SimpleNamespace(_lr_layer_id=28, gate=SimpleNamespace(bias=bias_mx))

    # Ground-truth direct K=4 Metal execution
    ref_out, _, ref_idx, ref_w = real_metal_decode_moe_parts(moe_deep, x_bf16, direct_k4_cfg)
    mx.eval(ref_out, ref_idx, ref_w)
    dispatched_topks.clear()

    # Patched decode_moe_parts with Moderate tier (L>=24 -> k=4)
    mock_dm = SimpleNamespace(decode_moe_parts=real_metal_decode_moe_parts, fused_decode_moe=lambda *a, **kw: None)
    try:
        install_deep_pruning_patch(DeepPruningConfig.from_tier("moderate"), decode_moe_mod=mock_dm, language_mod=None)
        pat_out, _, pat_idx, pat_w = mock_dm.decode_moe_parts(moe_deep, x_bf16, base_cfg)
        mx.eval(pat_out, pat_idx, pat_w)
        assert dispatched_topks == [4]  # genuinely dispatched TOPK=4 Metal kernel, NOT 6!
        assert pat_out.shape == (nb, dim) and pat_out.dtype == mx.bfloat16
        assert np.all(np.isfinite(np.asarray(pat_out.astype(mx.float32))))
        np.testing.assert_array_equal(np.asarray(pat_idx), np.asarray(ref_idx))
        np.testing.assert_allclose(np.asarray(pat_w), np.asarray(ref_w), atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(pat_out.astype(mx.float32)),
            np.asarray(ref_out.astype(mx.float32)),
            atol=1e-5,
        )
    finally:
        uninstall_deep_pruning_patch()

    # Also test adaptive weight-ratio mode end-to-end through _dispatch_adaptive_decode_moe_parts
    # on a realistic decode_moe-like module with real Metal kernels!
    adapt_dispatched_k: list[int] = []

    def _recording_down_r_wrapper(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        for tk, tv in template:
            if tk == "TOPK":
                adapt_dispatched_k.append(int(tv))
        return down_r(
            inputs=inputs[:4],
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
        )

    def _recording_down_s_wrapper(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        return down_s(
            inputs=inputs[:4],
            template=[*template, ("USE_MMA", 1)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
        )

    def _recording_up_factory(use_mma_k, fmts):
        def _run_up(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            # inputs: [slot_idx, w_flat, lim, xq_all, w1,s1,b1, w3,s3,b3, sw1,ss1,sb1, sw3,ss3,sb3]
            compact_in = [
                inputs[0], inputs[1], inputs[2], inputs[3],
                inputs[4], inputs[5], inputs[7], inputs[8],
                inputs[10], inputs[11], inputs[13], inputs[14],
            ]
            return up_k(
                inputs=compact_in,
                template=[*template, ("USE_MMA", 1 if use_mma_k else 0)],
                grid=grid,
                threadgroup=threadgroup,
                output_shapes=output_shapes,
                output_dtypes=output_dtypes,
            )

        return _run_up

    dummy_b = mx.zeros((8,), dtype=mx.float32)
    proj = lambda wt, sc: SimpleNamespace(weight=wt, scales=sc, biases=dummy_b)
    moe_full = SimpleNamespace(
        _lr_layer_id=28,
        gate=SimpleNamespace(routing_bias=lambda: bias_mx, bias=bias_mx),
        experts=SimpleNamespace(w1=proj(w1, s1), w3=proj(w3, s3), w2=proj(w2, s2)),
        shared_experts=SimpleNamespace(w1=proj(sw1, ss1), w3=proj(sw3, ss3), w2=proj(sw2, ss2)),
    )
    adapt_dm = SimpleNamespace(
        mx=mx,
        decode_moe_parts=real_metal_decode_moe_parts,
        fused_decode_moe=lambda *a, **kw: None,
        _gate=lambda m, x_in, c: (scores_mx, xq_f32),
        _formats=lambda m: (("mxfp4", 4, 32),) * 3 + (("mxfp8", 8, 32),) * 3,
        use_mma=lambda n: n >= 4,
        _oqh_io=lambda f: (False, False),
        _const=lambda vals: mx.array(list(vals), dtype=mx.float32),
        _parts=lambda p: (p.weight, p.scales, p.biases),
        _kernels_nb=lambda mma_f, fmts: (None, _recording_down_r_wrapper, _recording_down_s_wrapper),
        _UP_NB="",
        _UP_NB_MMA="",
        _lr_prune_adaptive_up_factory=_recording_up_factory,
    )
    adapt_cfg = DeepPruningConfig.from_env(
        {
            "OMLX_LR_PRUNE_FROM_LAYER": "24",
            "OMLX_LR_PRUNE_K_DEEP": "4",
            "OMLX_LR_PRUNE_MIN_WEIGHT_RATIO": "0.20",
        }
    )
    try:
        install_deep_pruning_patch(adapt_cfg, decode_moe_mod=adapt_dm, language_mod=None)
        ad_out, _, ad_idx, ad_w = adapt_dm.decode_moe_parts(moe_full, x_bf16, base_cfg)
        mx.eval(ad_out, ad_idx, ad_w)
        # All 4 tokens have ranks 4,5 < 0.20 * w0 -> adaptive dispatches TOPK=4 Metal kernel!
        assert adapt_dispatched_k == [4]
        assert ad_idx.shape == (nb, 4) and ad_w.shape == (nb, 4)
        np.testing.assert_allclose(np.asarray(ad_w).sum(axis=-1), np.full((nb,), 2.5, dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(
            np.asarray(ad_out.astype(mx.float32)),
            np.asarray(ref_out.astype(mx.float32)),
            atol=1e-5,
        )
    finally:
        uninstall_deep_pruning_patch()


def test_live_mode_dry_run_and_agreement_helper(tmp_path, monkeypatch, capsys) -> None:
    # 1. Parent OMLX_MODEL_DIR convention must resolve to DeepSeek-V4.1-Flash-1214 (not parent dir name!)
    fake_parent = tmp_path / "fake_models_parent"
    fake_parent.mkdir()
    monkeypatch.setenv("OMLX_MODEL_DIR", str(fake_parent))
    rc = epi.main(["--mode", "live", "--suite", "all", "--tiers", "conservative,moderate", "--resident-fraction", "0.43", "--dry-run"])
    assert rc == 0
    import json
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_id"] == "DeepSeek-V4.1-Flash-1214"
    assert payload["ppl"]["model_id"] == "DeepSeek-V4.1-Flash-1214"
    assert payload["speed"]["model_id"] == "DeepSeek-V4.1-Flash-1214"
    # resident_fraction must be preserved verbatim (no silent 0.48 override!)
    assert payload["ppl"]["resident_fraction"] == pytest.approx(0.43)
    assert payload["speed"]["resident_fraction"] == pytest.approx(0.43)

    # 2. Leaf model directory containing config.json resolves directly
    leaf = fake_parent / "Custom-V41-Leaf"
    leaf.mkdir()
    (leaf / "config.json").write_text("{}")
    parent_res, leaf_res, mid_res = epi.resolve_model_paths(str(leaf))
    assert parent_res == fake_parent and leaf_res == leaf and mid_res == "Custom-V41-Leaf"

    ag_same = epi._compute_text_agreement("def foo(): return 42", "def foo(): return 42")
    assert ag_same["char_similarity"] == 1.0 and ag_same["token_similarity"] == 1.0
    ag_diff = epi._compute_text_agreement("def foo(): return 42", "def bar(): return 99")
    assert 0.0 < ag_diff["char_similarity"] < 1.0


def test_standalone_offloaded_adaptive_and_zero_sync_no_host_sync(monkeypatch) -> None:
    """Regression test for #228: standalone OffloadedExpert adaptive format resolution & zero-sync mx.take."""
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required for real Metal kernel test")

    dim, inter, ne, nb = 512, 256, 16, 4
    mx.random.seed(19)
    w1 = mx.random.randint(0, 2**31 - 1, shape=(ne, inter, dim // 8), dtype=mx.uint32)
    s1 = mx.full((ne, inter, dim // 32), 120, dtype=mx.uint8)
    w3 = mx.random.randint(0, 2**31 - 1, shape=(ne, inter, dim // 8), dtype=mx.uint32)
    s3 = mx.full((ne, inter, dim // 32), 120, dtype=mx.uint8)
    w2 = mx.random.randint(0, 2**31 - 1, shape=(ne, dim, inter // 8), dtype=mx.uint32)
    s2 = mx.full((ne, dim, inter // 32), 120, dtype=mx.uint8)
    sw1 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss1 = mx.full((inter, dim // 32), 120, dtype=mx.uint8)
    sw3 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss3 = mx.full((inter, dim // 32), 120, dtype=mx.uint8)
    sw2 = mx.random.randint(0, 2**31 - 1, shape=(dim, inter // 4), dtype=mx.uint32)
    ss2 = mx.full((dim, inter // 32), 120, dtype=mx.uint8)
    x_bf16 = (mx.random.normal((nb, dim), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
    xq_f32 = x_bf16.astype(mx.float32).reshape(-1)
    dummy_b = mx.zeros((8,), dtype=mx.float32)
    bias_mx = mx.zeros((ne,), dtype=mx.float32)

    # Make expert 0 COLD (slot=-1) even though it has highest raw score; experts 1..4 resident!
    sc_np = np.full((nb, ne), 0.05, dtype=np.float32)
    sc_np[:, 0] = 5.0  # cold expert! Must be masked out in zero-sync mode!
    sc_np[:, 1] = 2.0
    sc_np[:, 2] = 1.6
    sc_np[:, 3] = 1.2
    sc_np[:, 4] = 0.9
    sc_np[:, 5] = 0.10  # weak tail (< 0.20 * 2.0) -> pruned!
    scores_mx = mx.array(sc_np.reshape(-1), dtype=mx.float32)
    st_np = np.arange(ne, dtype=np.int32)
    st_np[0] = -1  # mark expert 0 as cold
    st_mx = mx.array(st_np, dtype=mx.int32)
    mx.eval(w1, s1, w3, s3, w2, s2, sw1, ss1, sw3, ss3, sw2, ss2, x_bf16, xq_f32, scores_mx, bias_mx, st_mx)

    up_k = mx.fast.metal_kernel(
        name="test_dp_offload_up",
        input_names=["in_slots", "in_w", "limit", "xq", "w1", "s1p", "w3", "s3p", "sw1", "ss1", "sw3", "ss3"],
        output_names=["hq", "hqs"], source=epi._BENCH_UP_NB_MMA, header=epi._BENCH_HEADER,
    )
    down_r = mx.fast.metal_kernel(
        name="test_dp_offload_dr",
        input_names=["hq", "idx", "w2", "s2p"], output_names=["partial"], source=epi._BENCH_DOWN_R_NB, header=epi._BENCH_HEADER,
    )
    down_s = mx.fast.metal_kernel(
        name="test_dp_offload_ds",
        input_names=["hqs", "partial", "sw2", "ss2"], output_names=["out"], source=epi._BENCH_DOWN_S_NB, header=epi._BENCH_HEADER,
    )

    def _forbid_host_route(_idx):
        raise AssertionError("slots.route() must NOT be called when zero-sync is active!")

    proj = lambda wt, sc, fmt: SimpleNamespace(weight=wt, scales=sc, biases=dummy_b, _fmt=fmt)
    resident_expert = SimpleNamespace(
        w1=proj(w1, s1, ("mxfp4", 4, 32)), w3=proj(w3, s3, ("mxfp4", 4, 32)), w2=proj(w2, s2, ("mxfp4", 4, 32))
    )
    slots_obj = SimpleNamespace(
        prefix="language_model.layers.28.ffn.experts",
        expert=resident_expert,
        free=[],
        hits=0,
        _slot_table_mx=st_mx,
        route=_forbid_host_route,
    )
    moe_offload = SimpleNamespace(
        gate=SimpleNamespace(routing_bias=lambda: bias_mx, bias=bias_mx),
        experts=SimpleNamespace(slots=slots_obj),
        shared_experts=SimpleNamespace(
            w1=proj(sw1, ss1, ("mxfp8", 8, 32)), w3=proj(sw3, ss3, ("mxfp8", 8, 32)), w2=proj(sw2, ss2, ("mxfp8", 8, 32))
        ),
    )

    dispatched_k: list[int] = []
    def _up_factory(use_m, fmts):
        def _run(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            cin = [inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[7], inputs[8], inputs[10], inputs[11], inputs[13], inputs[14]]
            return up_k(inputs=cin, template=[*template, ("USE_MMA", 1 if use_m else 0)], grid=grid, threadgroup=threadgroup, output_shapes=output_shapes, output_dtypes=output_dtypes)
        return _run

    def _dr(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        for tk, tv in template:
            if tk == "TOPK":
                dispatched_k.append(int(tv))
        return down_r(inputs=inputs[:4], template=template, grid=grid, threadgroup=threadgroup, output_shapes=output_shapes, output_dtypes=output_dtypes)

    def _ds(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        return down_s(inputs=inputs[:4], template=[*template, ("USE_MMA", 1)], grid=grid, threadgroup=threadgroup, output_shapes=output_shapes, output_dtypes=output_dtypes)

    # Stock decode_moe._formats returns (None, None, None, ...) for OffloadedExpert — must NOT crash!
    standalone_dm = SimpleNamespace(
        mx=mx,
        decode_moe_parts=lambda *a, **kw: None,
        fused_decode_moe=lambda *a, **kw: None,
        _gate=lambda m, x_in, c: (scores_mx, xq_f32),
        _formats=lambda m: (None, None, None, ("mxfp8", 8, 32), ("mxfp8", 8, 32), ("mxfp8", 8, 32)),
        weight_format=lambda p: getattr(p, "_fmt", None),
        use_mma=lambda n: n >= 4,
        _oqh_io=lambda f: (False, False),
        _const=lambda vals: mx.array(list(vals), dtype=mx.float32),
        _parts=lambda p: (p.weight, p.scales, p.biases),
        _kernels_nb=lambda mma_f, fmts: (None, _dr, _ds),
        _UP_NB="",
        _UP_NB_MMA="",
        _lr_prune_adaptive_up_factory=_up_factory,
    )
    base_cfg = SimpleNamespace(
        dim=dim, moe_inter_dim=inter, n_routed_experts=ne, n_activated_experts=6,
        route_scale=2.5, swiglu_limit=7.0, norm_topk_prob=True,
    )
    monkeypatch.setenv("OMLX_LR_ZERO_SYNC_FROM_LAYER", "0")
    adapt_cfg = DeepPruningConfig.from_env(
        {"OMLX_LR_PRUNE_FROM_LAYER": "24", "OMLX_LR_PRUNE_K_DEEP": "4", "OMLX_LR_PRUNE_MIN_WEIGHT_RATIO": "0.20"}
    )
    try:
        install_deep_pruning_patch(adapt_cfg, decode_moe_mod=standalone_dm, language_mod=None)
        out, _, idx, w = standalone_dm.decode_moe_parts(moe_offload, x_bf16, base_cfg)
        mx.eval(out, idx, w)
        assert dispatched_k == [4]
        assert idx.shape == (nb, 4)
        # Expert 0 was cold (-1) and MUST have been masked out; experts 1..4 chosen!
        assert 0 not in np.asarray(idx).ravel().tolist()
        assert slots_obj.hits == nb * 4
        np.testing.assert_allclose(np.asarray(w).sum(axis=-1), np.full((nb,), 2.5, dtype=np.float32), atol=1e-5)
    finally:
        uninstall_deep_pruning_patch()


def test_second_install_patches_call_does_not_clobber_deep_pruning_hooks() -> None:
    """Regression test for #250/#251: update_wrapper preserves _lr_0810_fused_parts across re-install."""
    mx = pytest.importorskip("mlx.core")

    observed_k: list[int] = []

    def _sim_omlx0810_install_v41_fused(dm_mod, lm_mod):
        # Mirrors luckyroute/omlx_accel_0810.py:_install_v41_fused_decode_moe idempotency guard
        if not getattr(lm_mod.MoE.__call__, "_lr_0810_moe_call", False):
            orig_c = lm_mod.MoE.__call__
            def _wrapped_c(self, x):
                return orig_c(self, x)
            _wrapped_c._lr_0810_moe_call = True
            lm_mod.MoE.__call__ = _wrapped_c

        if getattr(dm_mod.decode_moe_parts, "_lr_0810_fused_parts", False):
            return True

        def _fused_parts(moe, x, config, mma=None, xq=None, normed=None, own_xq=None, beside=()):
            k_u = int(config.n_activated_experts)
            observed_k.append(k_u)
            nb = int(x.shape[0])
            return mx.zeros_like(x), None, mx.zeros((nb, k_u), dtype=mx.int32), mx.ones((nb, k_u), dtype=mx.float32)

        def _fused_1(moe, x, config):
            k_u = int(config.n_activated_experts)
            observed_k.append(k_u)
            return mx.zeros_like(x), mx.zeros((k_u,), dtype=mx.int32), mx.ones((k_u,), dtype=mx.float32)

        _fused_parts._lr_0810_fused_parts = True
        dm_mod.decode_moe_parts = _fused_parts
        dm_mod.fused_decode_moe = _fused_1
        return True

    class FakeMoE:
        def __call__(self, x):
            return x

    dm_mod = SimpleNamespace(decode_moe_parts=lambda *a, **kw: None, fused_decode_moe=lambda *a, **kw: None)
    lm_mod = SimpleNamespace(MoE=FakeMoE)

    # 1st install_patches() -> install_deep_pruning_patch() -> 2nd install_patches()!
    _sim_omlx0810_install_v41_fused(dm_mod, lm_mod)
    try:
        install_deep_pruning_patch(DeepPruningConfig.from_tier("moderate"), decode_moe_mod=dm_mod, language_mod=lm_mod)
        parts_after_dp = dm_mod.decode_moe_parts
        fused_after_dp = dm_mod.fused_decode_moe
        moe_call_after_dp = lm_mod.MoE.__call__

        assert getattr(parts_after_dp, "_lr_0810_fused_parts", False) is True
        assert getattr(parts_after_dp, "_lr_prune_wrapped", False) is True
        assert getattr(moe_call_after_dp, "_lr_0810_moe_call", False) is True

        # Calling omlx_accel_0810's installer a 2nd time MUST NOT clobber deep_pruning!
        _sim_omlx0810_install_v41_fused(dm_mod, lm_mod)
        assert dm_mod.decode_moe_parts is parts_after_dp
        assert dm_mod.fused_decode_moe is fused_after_dp
        assert lm_mod.MoE.__call__ is moe_call_after_dp

        base_cfg = SimpleNamespace(n_activated_experts=6)
        moe_deep = SimpleNamespace(experts=SimpleNamespace(slots=SimpleNamespace(prefix="language_model.layers.28.ffn.experts")))
        dm_mod.decode_moe_parts(moe_deep, mx.zeros((8, 16), dtype=mx.bfloat16), base_cfg)
        dm_mod.fused_decode_moe(moe_deep, mx.zeros((1, 1, 16), dtype=mx.bfloat16), base_cfg)
        assert observed_k == [4, 4]
    finally:
        uninstall_deep_pruning_patch()


# ---------------------------------------------------------------------------
# 5. Analytical Evaluator Sanity & Monotonicity Checks
# ---------------------------------------------------------------------------


def test_analytical_five_tier_projections_are_consistent() -> None:
    evidence = epi.load_repo_evidence()
    assert evidence["layer_sensitivity"]["n_layers"] == 40
    assert evidence["layer_sensitivity"]["max_min_ratio"] > 200.0

    rows = epi.compute_tier_projections(evidence, metal_bench=None)
    assert [r["tier"] for r in rows] == list(epi.TIER_ORDER)
    by_tier = {r["tier"]: r for r in rows}

    # Deeper/gentler tiers must have strictly lower predicted KL than aggressive tier
    assert by_tier["conservative"]["pred_kl"] < by_tier["balanced"]["pred_kl"]
    assert by_tier["balanced"]["pred_kl"] < by_tier["moderate"]["pred_kl"]
    assert by_tier["moderate"]["pred_kl"] < by_tier["aggressive"]["pred_kl"]

    # Tapered (L20..27 k=5, L28..39 k=4) must have higher savings than balanced
    assert by_tier["tapered"]["cycle_saved_ms"] > by_tier["balanced"]["cycle_saved_ms"]
    assert by_tier["aggressive"]["cycle_saved_ms"] > by_tier["moderate"]["cycle_saved_ms"]
    assert len(PRUNING_TIERS) == 5
