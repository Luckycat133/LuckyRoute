"""CPU-only unit tests & real-artifact verification for OnlineSelfCalibratingLuckyRoute
and CoActivationCliqueCache (`luckyroute/online_luckyroute.py`).

Verifies:
  1. Zero-Calibration Analytic Sensitivity Proxy:
     - Monotonic depth decay, scale invariance across score/softmax margins, NaN-free safety.
     - Real cross-model Spearman rho >= 0.90 across ALL frontier models in
       `artifacts/generalization/*.json` and `artifacts/deepseek_v41_profiles_v2.json`.
  2. Exact KL-Bregman Box-Simplex Projection & Hamilton Integer Rounding:
     - Exact KKT optimality and exact slot conservation `sum(C_L) == total_slots`
       across randomized feasible stress tests.
  3. OnlineSelfCalibratingLuckyRoute (Primal-Dual Mirror Descent):
     - Exact 0.0-ULP routing parity when `deltas == 0` (score-space and softmax-space).
     - Exact Stage-2 Speculative Batch-Union Free-Ride Monotonicity preservation.
     - Exact slot conservation at every step + epoch hysteresis throttling.
     - Convergence of shallow-heavy slot transfer & deep-heavy penalty taper from cold start.
     - Multiplicative Dual Ascent tracking of a target SSD miss-rate budget.
     - Regret bound certificate finiteness and O(1 / sqrt(T)) decay.
  4. OnlineCoActivationTracker & CoActivationCliqueCache:
     - O(1) sparse top-B memory footprint and lazy timestamp decay correctness.
     - Empirical-Bayes Dirichlet-shrunk Noisy-OR probability bounds [0, 1] and singleton
       false-positive immunity.
     - Exact resident capacity invariant (`res_count[L] <= capacities[L]`) including
       dynamic `resize_capacities`.
     - Intra-step prefetch pin protection (prefetched expert survives same-step evictions).
     - Strict demand-miss & post-switch miss reduction over LRU/LFU on planted Markov cliques.
  5. End-to-End Joint Integration:
     - OnlineSelfCalibratingLuckyRoute driving CoActivationCliqueCache with dynamic
       capacity resizing over speculative verify batches (`nb=5`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.online_luckyroute import (  # noqa: E402
    CoActivationCliqueCache,
    CoActivationCliqueConfig,
    OnlineCoActivationTracker,
    OnlineLuckyRouteConfig,
    OnlineSelfCalibratingLuckyRoute,
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
    evaluate_zero_shot_proxy_cross_model,
    hamilton_round_capacities,
    paired_bootstrap_ci,
    pearson_corr,
    project_box_simplex_kl,
    run_synthetic_markov_clique_ablation,
    spearman_corr,
)


# ---------------------------------------------------------------------------
# 1. Zero-Calibration Sensitivity Proxy Tests
# ---------------------------------------------------------------------------


def test_zero_shot_proxy_cold_start_and_scale_invariance() -> None:
    """Tier-0 cold start decays monotonically; Tier-1 router susceptibility is scale-invariant."""
    n_layers = 24
    proxy_score = ZeroShotSensitivityProxy(n_layers=n_layers)
    a0 = proxy_score.estimate_sensitivity(normalize=True)
    assert a0.shape == (n_layers,)
    assert abs(float(np.mean(a0)) - 1.0) < 1e-10
    assert np.all(np.diff(a0) < 0.0), "Cold-start depth law must decay strictly with depth"

    # Scale router margins by 10x (simulating softmax logits vs sigmoid scores):
    # normalized sensitivity MUST remain bit-for-bit identical!
    proxy_logit = ZeroShotSensitivityProxy(n_layers=n_layers)
    rng = np.random.default_rng(123)
    ent = np.linspace(0.90, 0.25, n_layers) + rng.uniform(-0.02, 0.02, n_layers)
    marg = np.linspace(0.10, 0.70, n_layers) + rng.uniform(0.0, 0.02, n_layers)
    for l in range(n_layers):  # noqa: E741
        proxy_score.observe_router(l, float(ent[l]), float(marg[l]))
        proxy_logit.observe_router(l, float(ent[l]), float(10.0 * marg[l]))

    a_sc = proxy_score.estimate_sensitivity(normalize=True)
    a_lg = proxy_logit.estimate_sensitivity(normalize=True)
    assert np.allclose(a_sc, a_lg, rtol=1e-12, atol=1e-12), "Sensitivity proxy must be margin-scale invariant"


def test_zero_shot_proxy_residual_dilution_and_non_monotonic_peak() -> None:
    """Online susceptibility detects a shallow layer (L01) more sensitive than L00."""
    proxy = ZeroShotSensitivityProxy(
        n_layers=8,
        cfg=ZeroShotSensitivityConfig(depth_decay=2.5, susceptibility_power=0.5, residual_norm_power=0.5),
    )
    # L01 has 3x smaller margin and higher entropy than L00 (as observed on DeepSeek-V4.1)
    margins = [0.30, 0.08, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    ents = [0.80, 0.96, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20]
    norms = [8.5, 8.6, 11.0, 15.0, 20.0, 26.0, 32.0, 38.0]
    for l in range(8):  # noqa: E741
        proxy.observe_router(l, ents[l], margins[l], mean_h_norm=norms[l])
    a_hat = proxy.estimate_sensitivity(normalize=True)
    assert a_hat[1] > a_hat[0], "Online susceptibility should lift sharper-bottleneck L01 above L00"
    assert a_hat[0] > a_hat[-1] * 5.0


def test_zero_shot_proxy_cross_model_real_artifacts() -> None:
    """Verify Spearman rho >= 0.90 across ALL frontier models in `artifacts/`."""
    artifacts_dir = REPO_ROOT / "artifacts"
    if not (artifacts_dir / "generalization").exists():
        pytest.skip("Generalization artifacts not present")

    report = evaluate_zero_shot_proxy_cross_model(artifacts_dir)
    assert len(report) >= 4, f"Expected >= 4 models evaluated, got {list(report.keys())}"
    for model_name, metrics in report.items():
        assert metrics["spearman_rho"] >= 0.90, (
            f"{model_name}: zero-shot Spearman rho={metrics['spearman_rho']:.4f} < 0.90"
        )
        assert metrics["log_pearson_r"] >= 0.87, (
            f"{model_name}: zero-shot log-Pearson r={metrics['log_pearson_r']:.4f} < 0.87"
        )


# ---------------------------------------------------------------------------
# 2. Exact Box-Simplex Projection & Hamilton Rounding Tests
# ---------------------------------------------------------------------------


def test_box_simplex_kl_projection_and_hamilton_rounding_stress() -> None:
    """Stress-test exact sum conservation, bounds, and KL-KKT proportionality."""
    rng = np.random.default_rng(7)
    for trial in range(50):
        n = int(rng.integers(4, 48))
        lo = int(rng.integers(16, 96))
        hi = int(rng.integers(lo + 20, lo + 250))
        tot = int(rng.integers(n * lo, n * hi + 1))
        c_raw = rng.lognormal(mean=0.0, sigma=1.2, size=n)

        c_proj = project_box_simplex_kl(c_raw, total_slots=tot, cap_lo=lo, cap_hi=hi)
        assert abs(float(np.sum(c_proj)) - float(tot)) < 1e-7
        assert np.all(c_proj >= lo - 1e-9) and np.all(c_proj <= hi + 1e-9)

        # Verify KKT optimality on strictly interior coordinates: c_proj[i] / c_raw[i] == const nu*
        interior = (c_proj > lo + 1e-5) & (c_proj < hi - 1e-5)
        if int(np.sum(interior)) >= 2:
            ratios = c_proj[interior] / c_raw[interior]
            assert float(np.max(ratios) - np.min(ratios)) / float(np.mean(ratios)) < 1e-6

        c_int = hamilton_round_capacities(c_proj, total_slots=tot, cap_lo=lo, cap_hi=hi)
        assert int(np.sum(c_int)) == tot
        assert int(np.min(c_int)) >= lo and int(np.max(c_int)) <= hi
        assert float(np.max(np.abs(c_int - c_proj))) < 1.0 + 1e-9


# ---------------------------------------------------------------------------
# 3. OnlineSelfCalibratingLuckyRoute (Primal-Dual Mirror Descent) Tests
# ---------------------------------------------------------------------------


def _exact_top_scores(scores: np.ndarray, bias: np.ndarray, topk: int, route_scale: float) -> tuple[np.ndarray, np.ndarray]:
    nb, _ = scores.shape
    z = scores + bias[None, :]
    out_idx = np.empty((nb, topk), dtype=np.uint32)
    for b in range(nb):
        # Lowest-index tie-breaking via stable argsort
        out_idx[b] = np.argsort(-z[b], kind="stable")[:topk].astype(np.uint32)
    chosen = np.take_along_axis(scores, out_idx.astype(np.int64), axis=-1)
    w = (chosen * (np.float32(route_scale) / (np.sum(chosen, axis=-1, keepdims=True) + np.float32(1e-20)))).astype(np.float32)
    return out_idx, w


def test_online_luckyroute_zero_delta_exact_parity_score_and_softmax() -> None:
    """At cold start (deltas == 0), route_layer matches exact top-k bit-for-bit (0.0 ULP)."""
    rng = np.random.default_rng(19)
    n_layers, n_experts, topk = 6, 64, 4

    # Score-space check
    cfg_sc = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 32, cap_lo=16, cap_hi=56, router_space="score",
    )
    ctrl_sc = OnlineSelfCalibratingLuckyRoute(cfg_sc)
    scores = rng.uniform(0.1, 2.0, size=(5, n_experts)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(n_experts,)).astype(np.float32)
    bias[3] = np.float32(-10000.0)  # dead expert immunity
    slot_table = np.full(n_experts, -1, dtype=np.int32)
    slot_table[:32] = np.arange(32, dtype=np.int32)

    idx_got, w_got = ctrl_sc.route_layer(0, scores, slot_table, bias=bias, route_scale=2.5)
    idx_ref, w_ref = _exact_top_scores(scores, bias, topk, route_scale=2.5)
    assert np.array_equal(idx_got, idx_ref)
    assert np.array_equal(w_got.view(np.uint32), w_ref.view(np.uint32))

    # Softmax-space check
    cfg_sm = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 32, cap_lo=16, cap_hi=56, router_space="softmax",
    )
    ctrl_sm = OnlineSelfCalibratingLuckyRoute(cfg_sm)
    logits = rng.normal(0.0, 1.5, size=(5, n_experts)).astype(np.float32)
    idx_sm, w_sm = ctrl_sm.route_layer(0, logits, slot_table, norm_topk_prob=True)
    ref_sm_idx = np.argsort(-logits, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
    shift = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(np.maximum(shift, np.float32(-80.0)))
    probs = (probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    ref_p = np.take_along_axis(probs, ref_sm_idx.astype(np.int64), axis=-1)
    ref_sm_w = (ref_p / (np.sum(ref_p, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    assert np.array_equal(idx_sm, ref_sm_idx)
    assert np.array_equal(w_sm.view(np.uint32), ref_sm_w.view(np.uint32))


def test_online_luckyroute_batch_union_monotonicity() -> None:
    """After online adaptation (deltas > 0), Stage-2 Batch-Union NEVER adds cold misses."""
    rng = np.random.default_rng(29)
    n_layers, n_experts, topk = 8, 64, 4
    cfg_bu = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 30, cap_lo=16, cap_hi=48, batch_union=True,
    )
    cfg_no = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 30, cap_lo=16, cap_hi=48, batch_union=False,
    )
    ctrl_bu = OnlineSelfCalibratingLuckyRoute(cfg_bu)
    ctrl_no = OnlineSelfCalibratingLuckyRoute(cfg_no)
    ctrl_bu.deltas[:] = np.linspace(0.05, 0.80, n_layers)
    ctrl_no.deltas[:] = ctrl_bu.deltas.copy()

    slot_table = np.full(n_experts, -1, dtype=np.int32)
    slot_table[:30] = np.arange(30, dtype=np.int32)
    in_ram = slot_table >= 0

    for l in range(n_layers):  # noqa: E741
        scores = rng.uniform(0.1, 2.0, size=(5, n_experts)).astype(np.float32)
        bias = rng.normal(0.0, 0.25, size=(n_experts,)).astype(np.float32)
        idx_bu, _ = ctrl_bu.route_layer(l, scores, slot_table, bias=bias)
        idx_no, _ = ctrl_no.route_layer(l, scores, slot_table, bias=bias)
        cold_bu = {int(e) for e in idx_bu.ravel() if not in_ram[e]}
        cold_no = {int(e) for e in idx_no.ravel() if not in_ram[e]}
        assert cold_bu.issubset(cold_no), f"Batch-Union added extra cold experts at L{l}: {cold_bu - cold_no}"


def test_online_luckyroute_primal_dual_convergence_and_hysteresis() -> None:
    """From uniform cold start, Mirror Descent shifts RAM shallow->deep and tapers delta deep>shallow."""
    rng = np.random.default_rng(42)
    n_layers, n_experts, topk = 12, 64, 4
    total_slots = n_layers * 30  # 360 slots
    cfg = OnlineLuckyRouteConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        total_slots=total_slots,
        cap_lo=16,
        cap_hi=48,
        lam_miss_init=0.20,
        rebalance_interval=4,  # Epoch hysteresis every 4 steps
        min_slot_transfer=1,
    )
    ctrl = OnlineSelfCalibratingLuckyRoute(cfg)

    # Zipf-like expert base scores per layer (heavier tail in shallow & deep)
    base_pop = np.zeros((n_layers, n_experts), dtype=np.float32)
    for l in range(n_layers):  # noqa: E741
        ranks = np.arange(1, n_experts + 1, dtype=np.float32)
        base_pop[l] = 1.8 * np.power(ranks, -0.35)

    for step in range(40):
        batch = [
            np.clip(base_pop[l][None, :] + rng.normal(0.0, 0.35, size=(24, n_experts)), 0.05, 5.0).astype(np.float32)
            for l in range(n_layers)  # noqa: E741
        ]
        tel = ctrl.step_update(batch, use_entropy_gate=False)
        # Exact slot conservation at EVERY step
        assert tel.total_slots_allocated == total_slots
        assert int(np.sum(ctrl.caps)) == total_slots
        # Hysteresis: zero slot moves on non-rebalance steps
        if (step + 1) % cfg.rebalance_interval != 0:
            assert tel.slots_moved == 0

    # Must transfer RAM slots from insensitive deep layers into sensitive shallow layers
    assert float(np.mean(ctrl.caps[:4])) > float(np.mean(ctrl.caps[-4:])) + 3.0, (
        f"Expected shallow caps > deep caps, got {ctrl.caps}"
    )
    # Must apply strictly stronger cold penalty on deep layers than shallow layers
    assert float(np.mean(ctrl.deltas[-4:])) > float(np.mean(ctrl.deltas[:4])) + 0.10, (
        f"Expected deep deltas > shallow deltas, got {ctrl.deltas}"
    )

    cert = ctrl.regret_bound_certificate()
    cert_long = ctrl.regret_bound_certificate(horizon_t=400)
    assert cert["avg_step_regret_bound"] > cert_long["avg_step_regret_bound"] > 0.0
    assert math.isfinite(cert["dual_budget_violation_bound"])


def test_online_luckyroute_dual_ascent_tracks_target_miss_budget() -> None:
    """Multiplicative Dual Ascent raises lam_miss when miss > target and lowers it when miss < target."""
    rng = np.random.default_rng(77)
    n_layers, n_experts, topk = 8, 48, 4
    base_pop = np.tile(1.5 * np.power(np.arange(1, n_experts + 1, dtype=np.float32), -0.30), (n_layers, 1))

    # Tight miss budget (0.01) -> lam_miss must rise
    cfg_tight = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 20, cap_lo=12, cap_hi=36,
        lam_miss_init=0.10, target_miss_rate=0.01, eta_dual=0.35,
    )
    ctrl_tight = OnlineSelfCalibratingLuckyRoute(cfg_tight)

    # Loose miss budget (0.35) -> lam_miss must drop
    cfg_loose = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=n_layers * 20, cap_lo=12, cap_hi=36,
        lam_miss_init=0.50, target_miss_rate=0.35, eta_dual=0.35,
    )
    ctrl_loose = OnlineSelfCalibratingLuckyRoute(cfg_loose)

    for _ in range(25):
        batch = [
            np.clip(base_pop[l][None, :] + rng.normal(0.0, 0.4, size=(20, n_experts)), 0.05, 5.0).astype(np.float32)
            for l in range(n_layers)  # noqa: E741
        ]
        ctrl_tight.step_update(batch, use_entropy_gate=False)
        ctrl_loose.step_update(batch, use_entropy_gate=False)

    assert ctrl_tight.lam_miss > cfg_tight.lam_miss_init * 1.5
    assert ctrl_loose.lam_miss < cfg_loose.lam_miss_init * 0.7


# ---------------------------------------------------------------------------
# 4. OnlineCoActivationTracker & CoActivationCliqueCache Tests
# ---------------------------------------------------------------------------


def test_coactivation_tracker_o1_sparse_memory_and_dirichlet_noisy_or() -> None:
    """Verify O(1) sparse memory, lazy decay, [0, 1] Noisy-OR bounds, and singleton immunity."""
    cfg = CoActivationCliqueConfig(
        n_layers=40, n_experts=384, topk=6, top_b_edges=16,
        track_horizon2=True, dirichlet_kappa=3.0, edge_decay=0.96,
    )
    tracker = OnlineCoActivationTracker(cfg)
    # 40 layers x 384 experts x 16 top-B x (2+4 bytes) x 2 horizons < 3.5 MB (vs ~30 MB Head 2!)
    assert tracker.memory_bytes < 3_500_000

    # Singleton observation MUST NOT exceed 1 / (1 + kappa) = 0.25 (false-positive immunity!)
    tracker.update(0, [5], [17], step=0, horizon=1)
    p_single = tracker.predict_downstream_probs(dst_layer=1, prev1_experts=[5], step=0)
    assert 0.0 < p_single[17] <= 0.25 + 1e-6

    # Repeated co-activation converges toward high Noisy-OR probability < 1.0
    for t in range(1, 30):
        tracker.update(0, [5, 6], [17, 18], step=t, horizon=1)
    p_rep = tracker.predict_downstream_probs(dst_layer=1, prev1_experts=[5, 6], step=29)
    assert 0.85 < p_rep[17] < 1.0 and 0.85 < p_rep[18] < 1.0

    # Dormant highway retention: idle steps do NOT erase learned topic highways!
    p_dormant = tracker.predict_downstream_probs(dst_layer=1, prev1_experts=[5, 6], step=729)
    assert abs(p_dormant[17] - p_rep[17]) < 1e-6

    # Active drift adaptation: when [5, 6] instead routes to [20, 21], old edges [17, 18] decay out!
    for t in range(730, 810):
        tracker.update(0, [5, 6], [20, 21], step=t, horizon=1)
    p_drifted = tracker.predict_downstream_probs(dst_layer=1, prev1_experts=[5, 6], step=810)
    assert p_drifted.get(20, 0.0) > 0.85 and p_drifted.get(17, 0.0) < 0.15


def test_clique_cache_capacity_invariants_prefetch_pin_and_dynamic_resize() -> None:
    """Verify resident count invariant, intra-step prefetch pinning, and dynamic resizing."""
    cfg = CoActivationCliqueConfig(
        n_layers=4, n_experts=32, topk=2, top_b_edges=8,
        prefetch_k=2, prefetch_threshold=0.45, dirichlet_kappa=2.0,
    )
    caps = [6, 6, 6, 6]
    cache = CoActivationCliqueCache(cfg, capacities=caps)

    # Train a strong highway: L0={0,1} -> L1={10,11}
    for _ in range(15):
        cache.step_token([[0, 1], [10, 11], [20, 21], [25, 26]])
        for l in range(4):  # noqa: E741
            assert int(cache.res_count[l]) <= cache.capacities[l]
            assert int(np.sum(cache.resident[l])) == int(cache.res_count[l])

    # Evict 10, 11 from L1 by repeatedly flooding L1 with 6 different active experts
    for _ in range(25):
        for k in range(3):
            cache.step_token([[2, 3], [2 * k, 2 * k + 1], [2, 3], [2, 3]])
    assert not cache.resident[1, 10]

    # Now activate L0={0,1}: cache MUST prefetch 10 & 11 into L1 BEFORE L1 runs!
    pf = cache.prefetch_for_layer(dst_layer=1, prev1_experts=[0, 1], step=cache.step)
    assert 10 in pf and 11 in pf
    assert cache.resident[1, 10] and cache.resident[1, 11]

    # Intra-step prefetch pin protection: admitting a third cold expert at same step must NOT evict 10 or 11!
    cache._admit(layer_idx=1, expert_id=30, step=cache.step, is_prefetch=False)
    assert cache.resident[1, 10] and cache.resident[1, 11]

    # Dynamic resizing (e.g. from OnlineSelfCalibratingLuckyRoute) enforces exact new bounds
    cache.resize_capacities([8, 4, 4, 8])
    for l in range(4):  # noqa: E741
        assert int(cache.res_count[l]) <= cache.capacities[l]
        assert int(np.sum(cache.resident[l])) == int(cache.res_count[l])


def test_clique_cache_beats_lru_and_lfu_on_planted_markov_cliques() -> None:
    """On multi-regime Markov expert highways, CoActivationCliqueCache beats LRU and LFU."""
    res = run_synthetic_markov_clique_ablation(
        n_layers=8, n_experts=128, topk=4, cap=40,
        n_regimes=4, tokens_per_regime=120, n_switches=6, seed=42,
    )
    assert res["clique_cache"]["demand_miss_rate"] < res["lru"]["demand_miss_rate"]
    assert res["clique_cache"]["demand_miss_rate"] < res["lfu"]["demand_miss_rate"]
    assert res["clique_cache"]["post_switch_miss_rate"] < res["lru"]["post_switch_miss_rate"]
    assert res["clique_cache"]["prefetch_window_precision"] >= 0.40


# ---------------------------------------------------------------------------
# 5. End-to-End Joint Integration (Online Controller + Clique Cache)
# ---------------------------------------------------------------------------


def test_joint_online_controller_and_clique_cache_speculative_batches() -> None:
    """End-to-end streaming loop: OnlineSelfCalibratingLuckyRoute + CoActivationCliqueCache (nb=5)."""
    rng = np.random.default_rng(101)
    n_layers, n_experts, topk = 6, 48, 4
    total_slots = n_layers * 22
    olr_cfg = OnlineLuckyRouteConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        total_slots=total_slots, cap_lo=12, cap_hi=36,
        lam_miss_init=0.18, rebalance_interval=2,
    )
    ctrl = OnlineSelfCalibratingLuckyRoute(olr_cfg)
    cc_cfg = CoActivationCliqueConfig(
        n_layers=n_layers, n_experts=n_experts, topk=topk,
        prefetch_k=2, prefetch_threshold=0.50,
    )
    cache = CoActivationCliqueCache(cc_cfg, capacities=ctrl.caps.tolist())

    pop = np.tile(1.6 * np.power(np.arange(1, n_experts + 1, dtype=np.float32), -0.35), (n_layers, 1))
    bias = np.zeros(n_experts, dtype=np.float32)

    for step in range(16):
        # Speculative verify batch of nb=5 tokens
        batch_scores = [
            np.clip(pop[l][None, :] + rng.normal(0.0, 0.3, size=(5, n_experts)), 0.05, 5.0).astype(np.float32)
            for l in range(n_layers)  # noqa: E741
        ]
        # Route each layer against live CoActivationCliqueCache slot tables
        routed_layers = []
        live_masks = []
        for l in range(n_layers):  # noqa: E741
            st = cache.get_slot_table(l)
            live_masks.append(cache.get_resident_mask(l).copy())
            idx, _ = ctrl.route_layer(l, batch_scores[l], st, bias=bias)
            routed_layers.append(idx)

        # Feed routed experts into CliqueCache (updates co-activation graph + issues lookahead prefetches)
        cache.step_token(routed_layers)
        # Update online Primal-Dual Mirror Descent controller and resize cache dynamically
        tel = ctrl.step_update(batch_scores, layer_resident_masks=live_masks, use_entropy_gate=True)
        if tel.slots_moved > 0:
            cache.resize_capacities(ctrl.caps.tolist())

        assert int(np.sum(ctrl.caps)) == total_slots
        assert int(np.sum(cache.capacities)) == total_slots
        for l in range(n_layers):  # noqa: E741
            assert int(cache.res_count[l]) <= int(cache.capacities[l])

    assert cache.stats.total_refs > 0
    assert 0.0 <= cache.stats.demand_miss_rate <= 1.0


def test_statistical_helpers_sanity() -> None:
    """Verify Spearman tie-handling, Pearson, and paired bootstrap CI."""
    x = [1.0, 2.0, 2.0, 4.0, 5.0]
    y = [10.0, 20.0, 20.0, 40.0, 50.0]
    assert abs(spearman_corr(x, y) - 1.0) < 1e-12
    assert abs(pearson_corr(x, y) - 1.0) < 1e-12
    m, lo, hi = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], [0.5, 1.0, 1.5, 2.0], n_boot=500, seed=1)
    assert lo <= m <= hi and abs(m - 1.25) < 1e-12
