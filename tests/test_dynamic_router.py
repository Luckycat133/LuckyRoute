"""CPU-only unit tests for Token-Adaptive Entropy/Margin-Gated Routing and Prior-Art Baselines.

Verifies:
  - Exact 0.0-ULP parity when cold penalty delta == 0 (score-space and softmax-space).
  - Normalized entropy bounds [0, 1], sharpness monotonicity, and NaN-free dead-expert immunity.
  - Token-adaptive entropy, concentration, and margin gate monotonicity.
  - Theorem 2 preservation: Stage-2 Speculative Batch-Union Free-Ride monotonicity
    (U_2 \\ R_L subseteq U_1 \\ R_L, strictly zero extra SSD reads).
  - Unperturbed weight normalization invariants.
  - Correctness & boundary invariants of all same-runtime prior-art baselines
    (`UniformPenalty`, `MarginBoundedCECAR`, `SensitivityGatingAdapMoE`).
  - Offline Apple Metal kernel compilation (`xcrun -sdk macosx metal -Wall -Wextra`)
    without invoking GPU or MLX.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.prior_art_ablation import (  # noqa: E402
    route_exact,
    route_margin_bounded_cecar,
    route_sensitivity_gating_adapmoe,
    route_static_luckyroute,
    route_uniform_penalty,
)
from luckyroute.dynamic_router import (  # noqa: E402
    EntropyGateConfig,
    EntropyGatedLuckyRoute,
    MarginGateConfig,
    MarginGatedLuckyRoute,
    build_standalone_metal_source,
    compute_entropy_concentration_gate,
    compute_margin_gate,
    compute_normalized_entropy,
    compute_softmax_entropy_gate,
    route_entropy_gated_batch_union_numpy,
    route_margin_gated_batch_union_numpy,
    route_softmax_entropy_gated_batch_union_numpy,
)


# ---------------------------------------------------------------------------
# 1. Exact 0.0-ULP Parity when delta == 0
# ---------------------------------------------------------------------------


def test_score_entropy_gated_zero_delta_exact_parity() -> None:
    """When cold_pen == 0, EntropyGatedLuckyRoute MUST match exact top-k bit-for-bit (0.0 ULP)."""
    rng = np.random.default_rng(7)
    nb, ne, topk = 5, 384, 6
    scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.3, size=(ne,)).astype(np.float32)
    # Include dead experts with -10000 bias (observed on DeepSeek-V4.1 L20/L30)
    bias[17] = np.float32(-10000.0)
    bias[211] = np.float32(-10000.0)
    slot_table = np.full(ne, -1, dtype=np.int32)
    slot_table[rng.choice(ne, size=184, replace=False)] = np.arange(184, dtype=np.int32)
    zero_pen = np.zeros(ne, dtype=np.float32)
    route_scale = 2.5

    ref_idx, ref_w = route_exact(scores, bias, topk=topk, route_scale=route_scale)

    for cfg in [
        EntropyGateConfig(),
        EntropyGateConfig.pure_entropy(),
        EntropyGateConfig(inv_temp=8.0, eta=2.0, g_min=0.1, beta=2.0, c_min=0.2, c_max=4.0),
    ]:
        router = EntropyGatedLuckyRoute(gate_cfg=cfg, batch_union=True, rank_scales=(0.55,))
        out_idx, out_w = router.route_scores(
            scores=scores,
            bias=bias,
            cold_pen=zero_pen,
            slot_table=slot_table,
            topk=topk,
            route_scale=route_scale,
        )
        assert np.array_equal(out_idx, ref_idx), "Index mismatch under zero penalty"
        # Bit-exact float32 equality on weights (0.0 ULP)
        assert np.array_equal(out_w.view(np.uint32), ref_w.view(np.uint32)), (
            f"Weight ULP mismatch: max_abs={np.max(np.abs(out_w - ref_w))}"
        )


def test_softmax_entropy_gated_zero_delta_exact_parity() -> None:
    """When cold_pen == 0, softmax EntropyGatedLuckyRoute matches exact softmax top-k at 0.0 ULP."""
    rng = np.random.default_rng(11)
    nb, ne, topk = 5, 256, 8
    logits = rng.normal(0.0, 1.5, size=(nb, ne)).astype(np.float32)
    slot_table = np.full(ne, -1, dtype=np.int32)
    slot_table[rng.choice(ne, size=120, replace=False)] = np.arange(120, dtype=np.int32)
    zero_pen = np.zeros(ne, dtype=np.float32)

    router = EntropyGatedLuckyRoute(
        gate_cfg=EntropyGateConfig.for_softmax_router(), batch_union=True, rank_scales=(0.60,)
    )
    out_idx, out_w = router.route_softmax(
        logits=logits, cold_pen=zero_pen, slot_table=slot_table, topk=topk, norm_topk_prob=True
    )

    ref_idx = np.argsort(-logits, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
    shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(np.maximum(shift, np.float32(-80.0)))
    probs = (probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    ref_p = np.take_along_axis(probs, ref_idx.astype(np.int64), axis=-1)
    ref_w = (ref_p / (np.sum(ref_p, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

    assert np.array_equal(out_idx, ref_idx)
    assert np.array_equal(out_w.view(np.uint32), ref_w.view(np.uint32))


def test_margin_gated_zero_delta_exact_parity() -> None:
    """When cold_pen == 0, MarginGatedLuckyRoute matches exact top-k bit-for-bit (0.0 ULP)."""
    rng = np.random.default_rng(19)
    nb, ne, topk = 4, 128, 6
    scores = rng.uniform(0.2, 2.0, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(ne,)).astype(np.float32)
    slot_table = np.full(ne, -1, dtype=np.int32)
    slot_table[:64] = np.arange(64, dtype=np.int32)
    zero_pen = np.zeros(ne, dtype=np.float32)

    ref_idx, ref_w = route_exact(scores, bias, topk=topk, route_scale=2.5)
    router = MarginGatedLuckyRoute(gate_cfg=MarginGateConfig(), batch_union=True)
    out_idx, out_w = router.route_scores(scores, bias, zero_pen, slot_table, topk=topk, route_scale=2.5)
    assert np.array_equal(out_idx, ref_idx)
    assert np.array_equal(out_w.view(np.uint32), ref_w.view(np.uint32))


# ---------------------------------------------------------------------------
# 2. Entropy & Gate Monotonicity + Numerical Stability
# ---------------------------------------------------------------------------


def test_normalized_entropy_bounds_monotonicity_and_dead_experts() -> None:
    """Normalized entropy stays in [0, 1], decreases monotonically with sharpness, and ignores -10000 bias."""
    ne = 64
    uniform_z = np.zeros((1, ne), dtype=np.float32)
    h_unif, _, _ = compute_normalized_entropy(uniform_z, inv_temp=1.0)
    assert np.isclose(h_unif[0], 1.0, atol=1e-5)

    # Strictly increasing peak sharpness -> strictly decreasing normalized entropy
    entropies = []
    for peak in [0.0, 1.0, 3.0, 6.0, 12.0, 30.0]:
        z = np.zeros((1, ne), dtype=np.float32)
        z[0, 0] = peak
        h, _, _ = compute_normalized_entropy(z, inv_temp=1.0)
        assert 0.0 <= float(h[0]) <= 1.0
        entropies.append(float(h[0]))
    for a, b in zip(entropies[:-1], entropies[1:]):
        assert a > b, f"Entropy failed to decrease monotonically: {entropies}"
    assert entropies[-1] < 1e-4

    # Dead experts at -10000 and -1e9 must produce finite, NaN-free results
    z_dead = np.ones((2, ne), dtype=np.float32)
    z_dead[:, :4] = np.float32(-10000.0)
    z_dead[:, 4] = np.float32(-1e9)
    h_dead, p_dead, _ = compute_normalized_entropy(z_dead, inv_temp=4.0)
    assert np.all(np.isfinite(h_dead))
    assert np.all(np.isfinite(p_dead))
    assert np.all(p_dead[:, :5] == 0.0)
    assert np.allclose(np.sum(p_dead, axis=-1), 1.0, atol=1e-5)


def test_entropy_and_concentration_gate_monotonicity() -> None:
    """Sharp tokens and dominant high-weight experts strictly receive lower cold penalties."""
    ne = 64
    bias = np.zeros(ne, dtype=np.float32)
    # Token 0: flat/uncertain distribution; Token 1: peaked/confident distribution
    sc = np.full((2, ne), 1.0, dtype=np.float32)
    sc[1, 0] = 3.5
    sc[1, 1] = 2.5

    # Pure entropy gate: flat token > sharp token
    g_pure, h_pure, _ = compute_entropy_concentration_gate(
        sc, bias, cfg=EntropyGateConfig.pure_entropy(inv_temp=2.0, eta=1.0, g_min=0.2)
    )
    assert h_pure[0] > h_pure[1]
    assert float(g_pure[0, 5]) > float(g_pure[1, 5])

    # Combined entropy + concentration gate: dominant expert 0 gets strictly smaller gate than tail expert 5
    g_comb, _, _ = compute_entropy_concentration_gate(sc, bias, cfg=EntropyGateConfig())
    assert float(g_comb[1, 0]) < float(g_comb[1, 1]) < float(g_comb[1, 5])

    # Softmax entropy + concentration gate: dominant logit expert gets strictly smaller gate
    lg = np.zeros((2, ne), dtype=np.float32)
    lg[1, 0] = 4.0
    lg[1, 1] = 2.0
    g_sm, h_sm, _, _ = compute_softmax_entropy_gate(lg, cfg=EntropyGateConfig.for_softmax_router())
    assert h_sm[0] > h_sm[1]
    assert float(g_sm[1, 0]) < float(g_sm[1, 1]) < float(g_sm[1, 5])

    # Margin gate: higher top-k margin strictly yields smaller penalty multiplier
    g_m, m_vals = compute_margin_gate(sc, bias, topk=4, cfg=MarginGateConfig())
    assert m_vals[1] > m_vals[0]
    assert g_m[1] < g_m[0]


def test_cold_miss_rate_monotonic_in_penalty_scale() -> None:
    """Increasing base cold penalty delta monotonically reduces (or preserves) cold misses."""
    rng = np.random.default_rng(101)
    nb, ne, topk = 32, 64, 6
    scores = rng.uniform(0.2, 2.0, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(ne,)).astype(np.float32)
    in_ram = np.zeros(ne, dtype=bool)
    in_ram[:32] = True

    prev_miss = 1.0
    for d in [0.0, 0.1, 0.25, 0.5, 1.0, 2.5]:
        cp = np.full(ne, d, dtype=np.float32)
        idx, _ = route_entropy_gated_batch_union_numpy(
            scores, bias, cp, in_ram, topk=topk, batch_union=False
        )
        miss = float(np.mean(~in_ram[idx]))
        assert miss <= prev_miss + 1e-9, f"Non-monotonic miss rate at delta={d}: {miss} > {prev_miss}"
        prev_miss = miss
    assert prev_miss < 0.05


# ---------------------------------------------------------------------------
# 3. Theorem 2 Preservation: 2-Stage Batch-Union Free-Ride Monotonicity
# ---------------------------------------------------------------------------


def test_theorem2_batch_union_zero_extra_ssd_reads_randomized() -> None:
    """Across 50 random verify batches, Stage 2 NEVER fetches any cold expert not in Stage 1 (U_2\\R subset U_1\\R)."""
    rng = np.random.default_rng(2026)
    ne, topk = 64, 6
    for trial in range(50):
        nb = int(rng.choice([2, 5, 8]))
        scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
        bias = rng.normal(0.0, 0.3, size=(ne,)).astype(np.float32)
        cold_pen = rng.uniform(0.15, 0.9, size=(ne,)).astype(np.float32)
        slot_table = np.full(ne, -1, dtype=np.int32)
        res = rng.choice(ne, size=30, replace=False)
        slot_table[res] = np.arange(30, dtype=np.int32)
        in_ram = slot_table >= 0
        pos_scale = (0.85 + 0.15 * np.arange(nb, dtype=np.float32)).astype(np.float32)
        rank_scale = np.array([0.60] + [1.0] * (topk - 1), dtype=np.float32)

        # Score-space EntropyGatedLuckyRoute
        idx_s1, _ = route_entropy_gated_batch_union_numpy(
            scores, bias, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=False
        )
        idx_s2, w_s2 = route_entropy_gated_batch_union_numpy(
            scores, bias, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=True
        )
        cold_u1 = {int(e) for e in idx_s1.reshape(-1) if not in_ram[int(e)]}
        cold_u2 = {int(e) for e in idx_s2.reshape(-1) if not in_ram[int(e)]}
        assert cold_u2.issubset(cold_u1), f"Trial {trial}: Stage 2 added cold experts {cold_u2 - cold_u1}"
        assert np.allclose(np.sum(w_s2, axis=-1), 1.0, atol=1e-5)

        # Softmax-space EntropyGatedLuckyRoute
        lg = rng.normal(0.0, 1.5, size=(nb, ne)).astype(np.float32)
        sm_s1, _ = route_softmax_entropy_gated_batch_union_numpy(
            lg, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=False
        )
        sm_s2, sm_w2 = route_softmax_entropy_gated_batch_union_numpy(
            lg, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=True
        )
        sm_c1 = {int(e) for e in sm_s1.reshape(-1) if not in_ram[int(e)]}
        sm_c2 = {int(e) for e in sm_s2.reshape(-1) if not in_ram[int(e)]}
        assert sm_c2.issubset(sm_c1), f"Trial {trial} softmax: Stage 2 added cold experts {sm_c2 - sm_c1}"
        assert np.allclose(np.sum(sm_w2, axis=-1), 1.0, atol=1e-5)

        # MarginGatedLuckyRoute
        mg_s1, _ = route_margin_gated_batch_union_numpy(
            scores, bias, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=False
        )
        mg_s2, _ = route_margin_gated_batch_union_numpy(
            scores, bias, cold_pen, slot_table, topk, pos_scale, rank_scale, batch_union=True
        )
        mg_c1 = {int(e) for e in mg_s1.reshape(-1) if not in_ram[int(e)]}
        mg_c2 = {int(e) for e in mg_s2.reshape(-1) if not in_ram[int(e)]}
        assert mg_c2.issubset(mg_c1), f"Trial {trial} margin: Stage 2 added cold experts {mg_c2 - mg_c1}"


def test_batch_union_constructive_free_ride() -> None:
    """Token 1 free-rides on cold expert 4 committed by Token 0 with zero extra SSD reads."""
    in_ram = np.array([True, True, True, True, False, False, False, False], dtype=bool)
    bias = np.zeros(8, dtype=np.float32)
    scores = np.array(
        [
            [1.0, 0.9, 0.2, 0.1, 3.5, 0.1, 0.1, 0.1],  # Token 0 strongly wants cold expert 4
            [1.0, 0.95, 0.2, 0.1, 1.15, 0.1, 0.1, 0.1],  # Token 1 prefers cold expert 4 by 0.20 < pen
        ],
        dtype=np.float32,
    )
    cold_pen = np.full(8, 0.80, dtype=np.float32)

    idx_no_bu, _ = route_entropy_gated_batch_union_numpy(
        scores, bias, cold_pen, in_ram, topk=2, batch_union=False
    )
    idx_bu, w_bu = route_entropy_gated_batch_union_numpy(
        scores, bias, cold_pen, in_ram, topk=2, batch_union=True
    )

    assert 4 in set(idx_no_bu[0].tolist())
    assert 4 not in set(idx_no_bu[1].tolist())  # Blocked without batch-union
    assert 4 in set(idx_bu[0].tolist())
    assert 4 in set(idx_bu[1].tolist())  # Free-rides in Stage 2!
    cold_fetched = {int(e) for e in idx_bu.reshape(-1) if not in_ram[int(e)]}
    assert cold_fetched == {4}
    assert np.allclose(np.sum(w_bu, axis=-1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Prior-Art Baselines Correctness & Pareto Dominance Check
# ---------------------------------------------------------------------------


def test_prior_art_baselines_invariants() -> None:
    """Verify exact boundary behavior of UniformPenalty, MarginBoundedCECAR, and SensitivityGatingAdapMoE."""
    rng = np.random.default_rng(77)
    nb, ne, topk = 16, 32, 4
    scores = rng.uniform(0.2, 2.5, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(ne,)).astype(np.float32)
    in_ram = np.zeros(ne, dtype=bool)
    in_ram[:16] = True

    ex_idx, ex_w = route_exact(scores, bias, topk=topk, route_scale=2.5)

    # UniformPenalty: delta=0 == ExactBaseline; large delta -> 0 misses
    u0_idx, u0_w = route_uniform_penalty(scores, bias, in_ram, topk=topk, delta=0.0, route_scale=2.5)
    assert np.array_equal(u0_idx, ex_idx)
    assert np.array_equal(u0_w.view(np.uint32), ex_w.view(np.uint32))
    u_big_idx, _ = route_uniform_penalty(scores, bias, in_ram, topk=topk, delta=50.0, route_scale=2.5)
    assert float(np.mean(~in_ram[u_big_idx])) == 0.0

    # MarginBoundedCECAR: threshold=0 == ExactBaseline; large threshold -> 0 misses
    c0_idx, c0_w = route_margin_bounded_cecar(
        scores, bias, in_ram, topk=topk, margin_threshold=0.0, route_scale=2.5
    )
    assert np.array_equal(c0_idx, ex_idx)
    assert np.allclose(c0_w, ex_w, atol=1e-6)
    c_big_idx, _ = route_margin_bounded_cecar(
        scores, bias, in_ram, topk=topk, margin_threshold=50.0, route_scale=2.5
    )
    assert float(np.mean(~in_ram[c_big_idx])) == 0.0

    # CECAR reuse warmth strictly protects warm cold experts (miss_warm >= miss_no_warm)
    warmth = np.ones(ne, dtype=np.float32)
    c_nowarm, _ = route_margin_bounded_cecar(
        scores, bias, in_ram, topk=topk, margin_threshold=0.6, reuse_warmth=None, warmth_alpha=0.5
    )
    c_warm, _ = route_margin_bounded_cecar(
        scores, bias, in_ram, topk=topk, margin_threshold=0.6, reuse_warmth=warmth, warmth_alpha=0.5
    )
    assert float(np.mean(~in_ram[c_warm])) >= float(np.mean(~in_ram[c_nowarm]))

    # SensitivityGatingAdapMoE: weights sum to route_scale; at least min_active_k non-zero weights
    a_idx, a_w = route_sensitivity_gating_adapmoe(
        scores, bias, in_ram, topk=topk, cum_prob_threshold=0.65, min_active_k=2, route_scale=2.5
    )
    assert np.allclose(np.sum(a_w, axis=-1), 2.5, atol=1e-5)
    assert np.all(np.sum(a_w > 0.0, axis=-1) >= 2)
    # Threshold=1.0 retains all exact top-k experts
    a_full_idx, a_full_w = route_sensitivity_gating_adapmoe(
        scores, bias, in_ram, topk=topk, cum_prob_threshold=1.01, min_active_k=topk, route_scale=2.5
    )
    assert np.array_equal(a_full_idx, ex_idx)
    assert np.allclose(a_full_w, ex_w, atol=1e-6)


def test_entropy_gated_tightens_pareto_over_static() -> None:
    """On heterogeneous sharp/flat tokens, EntropyGatedLuckyRoute achieves lower L2 & higher Top-1 at matched miss."""
    rng = np.random.default_rng(314)
    n_tok, ne, topk = 512, 128, 6
    # Heterogeneous sharp + flat scores
    scores = rng.uniform(0.3, 1.3, size=(n_tok, ne)).astype(np.float32)
    sharp_rows = rng.random(n_tok) < 0.4
    for i in np.where(sharp_rows)[0]:
        sp = rng.choice(ne, size=2, replace=False)
        scores[i, sp] += rng.uniform(1.2, 2.2, size=2).astype(np.float32)
    bias = rng.normal(0.0, 0.15, size=(ne,)).astype(np.float32)

    ex_idx, ex_w = route_exact(scores, bias, topk=topk, route_scale=1.0)
    counts = np.bincount(ex_idx.reshape(-1), minlength=ne)
    ram = np.zeros(ne, dtype=bool)
    ram[np.argsort(-counts, kind="stable")[: int(0.48 * ne)]] = True

    ex_w_full = np.zeros((n_tok, ne), dtype=np.float32)
    np.put_along_axis(ex_w_full, ex_idx.astype(np.int64), ex_w, axis=-1)
    ex_top1 = ex_idx[:, 0]

    def eval_pair(idx: np.ndarray, w: np.ndarray):
        w_full = np.zeros((n_tok, ne), dtype=np.float32)
        np.put_along_axis(w_full, idx.astype(np.int64), w, axis=-1)
        l2 = float(np.mean(np.sum((ex_w_full - w_full) ** 2, axis=-1)))
        miss = float(np.mean(~ram[idx]))
        top1 = float(np.mean(ex_top1 == idx[:, 0]))
        return miss, l2, top1

    st_idx, st_w = route_static_luckyroute(
        scores, bias, np.full(ne, 0.45, dtype=np.float32), ram, topk=topk, batch_union=False
    )
    st_miss, st_l2, st_top1 = eval_pair(st_idx, st_w)

    # Tune EntropyGated penalty via binary search to match or beat Static miss rate
    lo, hi = 0.2, 3.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        eg_idx, eg_w = route_entropy_gated_batch_union_numpy(
            scores, bias, np.full(ne, mid, dtype=np.float32), ram, topk=topk, batch_union=False
        )
        if float(np.mean(~ram[eg_idx])) > st_miss:
            lo = mid
        else:
            hi = mid
    eg_idx, eg_w = route_entropy_gated_batch_union_numpy(
        scores, bias, np.full(ne, hi, dtype=np.float32), ram, topk=topk, batch_union=False
    )
    eg_miss, eg_l2, eg_top1 = eval_pair(eg_idx, eg_w)

    assert eg_miss <= st_miss + 0.005
    assert eg_l2 < st_l2, f"Expected EntropyGated L2 ({eg_l2:.5f}) < Static L2 ({st_l2:.5f})"
    assert eg_top1 > st_top1, f"Expected EntropyGated Top-1 ({eg_top1:.4f}) > Static Top-1 ({st_top1:.4f})"


# ---------------------------------------------------------------------------
# 5. Offline Apple Metal Kernel Compilation Check (CPU-Only, Zero GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="Apple xcrun metal toolchain unavailable")
def test_metal_kernels_compile_cleanly_offline() -> None:
    """Statically compile both fused Metal kernels with -Wall -Wextra (pure CPU, zero GPU)."""
    with tempfile.TemporaryDirectory() as td:
        for kind, ne, topk in [("score", 384, 6), ("softmax", 256, 8)]:
            src = build_standalone_metal_source(kind=kind, ne=ne, topk=topk, batch_union=1)
            mpath = Path(td) / f"{kind}.metal"
            airpath = Path(td) / f"{kind}.air"
            mpath.write_text(src)
            res = subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-Wall", "-Wextra", "-c", str(mpath), "-o", str(airpath)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Metal compile failed for {kind}:\n{res.stderr}"
            assert res.stderr.strip() == "", f"Unexpected Metal compiler warnings for {kind}:\n{res.stderr}"
