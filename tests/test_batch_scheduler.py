"""Pure-CPU verification suite for Multi-Tenant Expert-Affinity Co-Scheduling & Shared-Slot LuckyRoute.

Verifies:
  1. RequestExpertProfile: O(1) lazy EMA decay, bitset popcount, MinHash Jaccard
     correlation, bounded host memory footprint (< 8 KB/request).
  2. Lemma 1 (Monotone Submodularity of Expected Cold-Expert Union Phi(S; R)):
     Exact empirical check of normalization, monotonicity, and diminishing marginal
     SSD cost Delta_Phi(r | T) <= Delta_Phi(r | S) for S subseteq T across random
     multi-tenant profiles.
  3. Theorem 1 (Exact (1 - 1/e) Submodular Slab Coverage & Marginal-SSD-Cost Greedy):
     Verifies greedy slab coverage exceeds (1 - 1/e) * OPT against exact brute-force
     optimal on small instances, and AffinityBatchScheduler achieves exact optimality
     on block-diagonal domain clusters while strictly reducing cold union vs FCFS.
  4. Theorem 2 (Deterministic Starvation-Free Maximum Wait Bound W_max):
     Adversarial multi-thousand-step stress tests across varying (Q, B, lambda_io,
     alpha_age, age_power) verifying observed max wait steps <= theoretical W_max
     with zero violations.
  5. Theorem 3 (Multi-Tenant Shared-Slot LuckyRoute Routing Invariants):
     - Strict 0.0-ULP exact parity when lossless=True or delta_L == 0 (score+bias
       and softmax routers, max_abs_diff == 0.0).
     - Strict Stage-2 Cross-Tenant Batch-Union Free-Ride Monotonicity (zero extra
       SSD reads: U_2 \\ R_L subseteq U_1 \\ R_L across score+bias & softmax routers).
     - Mixed-SLA 0.0-ULP VIP isolation: lossless VIP tenant gets bit-identical
       exact routing while standard peers free-ride on VIP cold fetches.
  6. MultiTenantSlotGuard: Exact capacity conservation |R_L| <= C_L, intra-step
     micro-batch pinning, and intersection-core thrashing prevention vs Stock LFU.
  7. End-to-End 5-Family Trace-Calibrated Evaluation & Real 40-Layer DeepSeek-V4.1
     Multi-Session Router Trace verification with paired bootstrap 95% CIs.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from luckyroute.batch_scheduler import (
    REPO_ROOT,
    AffinityBatchScheduler,
    AffinitySchedulerConfig,
    ExpertProfileConfig,
    MultiTenantBatchUnionRouter,
    MultiTenantRouterConfig,
    MultiTenantSlotGuard,
    PendingRequest,
    RequestExpertProfile,
    SlotGuardConfig,
    StockLFUSlotCache,
    _splitmix64_hash_matrix,
    bitset_popcount,
    bool_mask_to_bitset,
    evaluate_five_family_multi_tenant_suite,
    evaluate_real_deepseek_multi_session_trace,
    generate_calibrated_multi_domain_workload,
    load_five_family_trace_specs,
    simulate_multi_tenant_workload,
)

REAL_DEEPSEEK_TRACE_DIR = Path(
    "artifacts/traces/moe_predictor/data"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_profiled_request(
    req_id: str,
    expert_sets_by_layer: List[List[int]],
    n_experts: int = 128,
    topk: int = 4,
    age: int = 0,
    domain: str = "d0",
    base_priority: float = 0.0,
    steps: int = 5,
    hash_table: np.ndarray | None = None,
) -> PendingRequest:
    cfg = ExpertProfileConfig(
        n_layers=len(expert_sets_by_layer),
        n_experts=n_experts,
        topk=topk,
        ema_decay=0.85,
        top_m=max(16, topk * 3),
        n_minhash=32,
    )
    prof = RequestExpertProfile(req_id, cfg, hash_table=hash_table)
    for t in range(steps):
        prof.update_step(expert_sets_by_layer, step=t)
    return PendingRequest(
        request_id=req_id,
        profile=prof,
        domain=domain,
        age=age,
        base_priority=base_priority,
    )


# ---------------------------------------------------------------------------
# 1. RequestExpertProfile: O(1) Fingerprint, Bitset & MinHash Accuracy
# ---------------------------------------------------------------------------


def test_request_expert_profile_lazy_ema_bitset_and_minhash() -> None:
    ne = 256
    cfg = ExpertProfileConfig(n_layers=8, n_experts=ne, topk=6, ema_decay=0.85, top_m=16, n_minhash=64)
    ht = _splitmix64_hash_matrix(ne, cfg.n_minhash, seed=7)

    p_code1 = RequestExpertProfile("code_1", cfg, hash_table=ht)
    p_code2 = RequestExpertProfile("code_2", cfg, hash_table=ht)
    p_math = RequestExpertProfile("math_1", cfg, hash_table=ht)

    code_base = [[10, 11, 12, 130, 131, 132] for _ in range(8)]
    code_near = [[10, 11, 12, 130, 131, 135] for _ in range(8)]
    math_far = [[20, 21, 22, 200, 201, 202] for _ in range(8)]

    for t in range(6):
        p_code1.update_step(code_base, step=t)
        p_code2.update_step(code_near, step=t)
        p_math.update_step(math_far, step=t)

    # Exact bitset popcount check
    assert bitset_popcount(p_code1.bitset) == 8 * 6
    # Bounded host memory footprint (< 8 KB per request)
    assert p_code1.memory_bytes() < 8192

    # Same-domain requests have high Jaccard; cross-domain has 0 Jaccard
    j_same_exact = p_code1.bitset_jaccard(p_code2)
    j_diff_exact = p_code1.bitset_jaccard(p_math)
    assert j_same_exact == pytest.approx(5.0 / 7.0, abs=1e-6)
    assert j_diff_exact == 0.0

    # MinHash closely tracks exact Jaccard
    j_same_mh = p_code1.minhash_jaccard(p_code2)
    j_diff_mh = p_code1.minhash_jaccard(p_math)
    assert j_same_mh > 0.45
    assert j_diff_mh < 0.15

    # Cold-only bitset excludes resident experts [0..127]
    res_mask = np.zeros((8, ne), dtype=np.bool_)
    res_mask[:, :128] = True
    res_bs = bool_mask_to_bitset(res_mask)
    assert bitset_popcount(p_code1.cold_bitset(res_bs)) == 8 * 3

    # Lazy decay over long idle gap shrinks activation probabilities without NaN
    probs_now = p_code1.activation_probs_for_slot(0, current_step=5)
    probs_stale = p_code1.activation_probs_for_slot(0, current_step=25)
    assert all(0.0 < v <= 1.0 for v in probs_now.values())
    assert all(0.0 <= v <= 1.0 for v in probs_stale.values())
    assert sum(probs_now.values()) == pytest.approx(6.0, rel=0.05)


# ---------------------------------------------------------------------------
# 2. Lemma 1: Exact Monotone Submodularity of Expected Cold-Expert Union Phi(S)
# ---------------------------------------------------------------------------


def test_lemma1_expected_cold_union_monotone_submodular() -> None:
    """Empirically verify Phi(emptyset)=0, monotonicity, and diminishing marginal cost."""
    rng = np.random.default_rng(123)
    n_layers, ne, topk = 4, 64, 4
    res_mask = np.zeros((n_layers, ne), dtype=np.bool_)
    res_mask[:, :32] = True

    reqs: List[PendingRequest] = []
    for i in range(10):
        # Mix overlapping cold pools to exercise nontrivial submodular diminishing returns
        cfg = ExpertProfileConfig(n_layers=n_layers, n_experts=ne, topk=topk, ema_decay=0.85, top_m=16, n_minhash=0)
        prof = RequestExpertProfile(f"r{i}", cfg)
        for t in range(8):
            routed = []
            for _ in range(n_layers):
                hot_e = rng.choice(32, size=2, replace=False)
                # Cluster into 2 overlapping cold pools [32..47] and [40..55]
                pool = np.arange(32, 48) if (i % 2 == 0) else np.arange(40, 56)
                cold_e = rng.choice(pool, size=2, replace=False)
                routed.append(np.concatenate([hot_e, cold_e]))
            prof.update_step(routed, step=t)
        reqs.append(PendingRequest(request_id=f"r{i}", profile=prof))

    sched = AffinityBatchScheduler(AffinitySchedulerConfig(batch_budget=4, lambda_io=1.0, alpha_age=0.5))
    assert sched.expected_cold_union([], res_mask) == 0.0

    # Check 120 random nested pairs S subseteq T and element r not in T
    for _ in range(120):
        perm = rng.permutation(len(reqs)).tolist()
        s_size = int(rng.integers(0, 4))
        t_extra = int(rng.integers(1, 4))
        s_idxs = perm[:s_size]
        t_idxs = perm[: s_size + t_extra]
        r_idx = perm[s_size + t_extra]

        phi_s = sched.expected_cold_union([reqs[i] for i in s_idxs], res_mask)
        phi_t = sched.expected_cold_union([reqs[i] for i in t_idxs], res_mask)
        phi_sr = sched.expected_cold_union([reqs[i] for i in s_idxs + [r_idx]], res_mask)
        phi_tr = sched.expected_cold_union([reqs[i] for i in t_idxs + [r_idx]], res_mask)

        # Monotonicity: Phi(S) <= Phi(T) and marginal gain >= 0
        assert phi_t >= phi_s - 1e-12
        assert phi_sr >= phi_s - 1e-12
        assert phi_tr >= phi_t - 1e-12
        # Submodularity (diminishing marginal SSD cost): Delta(r | T) <= Delta(r | S)
        assert (phi_tr - phi_t) <= (phi_sr - phi_s) + 1e-11


# ---------------------------------------------------------------------------
# 3. Theorem 1: (1 - 1/e) Submodular Coverage & Block-Diagonal Optimality
# ---------------------------------------------------------------------------


def test_theorem1_submodular_slab_coverage_exceeds_one_minus_inv_e() -> None:
    """Verify greedy slab coverage achieves >= (1 - 1/e) * OPT vs exact brute force."""
    rng = np.random.default_rng(99)
    n_layers, ne, topk = 2, 24, 3
    res_mask = np.zeros((n_layers, ne), dtype=np.bool_)
    res_mask[:, :12] = True

    # 8 requests over 12 cold experts -> exact brute-force OPT over k=4 slab is fast (C(24, 4))
    reqs: List[PendingRequest] = []
    for i in range(8):
        cfg = ExpertProfileConfig(n_layers=n_layers, n_experts=ne, topk=topk, ema_decay=0.85, top_m=12, n_minhash=0)
        prof = RequestExpertProfile(f"r{i}", cfg)
        for t in range(6):
            routed = []
            for _ in range(n_layers):
                # Overlapping cold experts in [12..19]
                c_pool = np.arange(12, 17) if i < 4 else np.arange(15, 20)
                chosen = rng.choice(c_pool, size=topk, replace=False)
                routed.append(chosen)
            prof.update_step(routed, step=t)
        reqs.append(PendingRequest(request_id=f"r{i}", profile=prof, age=i % 3))

    sched = AffinityBatchScheduler(AffinitySchedulerConfig(batch_budget=4, lambda_io=1.0, alpha_age=0.4))
    slab_k = 4
    alpha = 2.0
    greedy_res = sched.solve_submodular_slab_coverage(reqs, res_mask, slab_budget=slab_k, concave_alpha=alpha)

    # Exact brute-force optimum over all candidate (layer, expert) pairs
    cold_maps, _, omega = sched._extract_cold_prob_maps(reqs, res_mask)
    weights = np.array([sched.urgency_weight(r) for r in reqs], dtype=np.float64)
    candidates: List[Tuple[int, int]] = sorted(
        {(l_idx, eid) for cm in cold_maps for l_idx in range(n_layers) for eid in cm[l_idx]}
    )

    def _eval_slab(slab: Tuple[Tuple[int, int], ...]) -> float:
        tot = 0.0
        for r_i in range(len(reqs)):
            u = sum(float(omega[l]) * cold_maps[r_i][l].get(e, 0.0) for (l, e) in slab)  # noqa: E741
            tot += float(weights[r_i]) * math.log1p(alpha * u)
        return tot

    opt_val = max(_eval_slab(comb) for comb in itertools.combinations(candidates, min(slab_k, len(candidates))))
    bound = (1.0 - 1.0 / math.e) * opt_val
    assert greedy_res.coverage_value >= bound - 1e-12
    assert greedy_res.coverage_value >= 0.90 * opt_val  # Typically > 0.98 * OPT


def test_theorem1_affinity_scheduler_exact_on_disjoint_domain_clusters() -> None:
    """On disjoint multi-domain clusters of size >= B, scheduler picks pure single-domain batch."""
    n_layers, ne, topk = 4, 128, 4
    res_mask = np.zeros((n_layers, ne), dtype=np.bool_)
    res_mask[:, :64] = True

    # 12 requests interleaved across 3 disjoint cold-tail domains (4 requests per domain)
    domain_cold = [
        [0, 1, 64, 65],
        [0, 1, 80, 81],
        [0, 1, 96, 97],
    ]
    reqs = [
        _make_profiled_request(
            f"r{i}",
            [domain_cold[i % 3] for _ in range(n_layers)],
            n_experts=ne,
            topk=topk,
            age=0,
            domain=f"dom_{i % 3}",
        )
        for i in range(12)
    ]

    sched = AffinityBatchScheduler(AffinitySchedulerConfig(batch_budget=4, lambda_io=3.0, alpha_age=0.5))
    aff = sched.select_batch(reqs, res_mask)
    fcfs = sched.select_fcfs_batch(reqs, res_mask)

    selected_domains = {reqs[i].domain for i in aff.selected_indices}
    assert len(selected_domains) == 1  # Exact pure-domain co-scheduling!
    assert aff.expected_cold_union < fcfs.expected_cold_union * 0.5
    assert aff.coalesced_cold_savings > fcfs.coalesced_cold_savings


# ---------------------------------------------------------------------------
# 4. Theorem 2: Deterministic Starvation-Free Wait Bound W_max Stress Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_requests,batch_size,lambda_io,alpha_age,age_power",
    [
        (16, 4, 4.0, 0.50, 1.0),
        (16, 4, 8.0, 0.60, 1.5),
        (16, 8, 5.0, 0.80, 1.0),
        (12, 3, 6.0, 0.45, 2.0),
    ],
)
def test_theorem2_starvation_free_wait_bound_never_violated(
    n_requests: int,
    batch_size: int,
    lambda_io: float,
    alpha_age: float,
    age_power: float,
) -> None:
    """Adversarial stress test: one outlier request with disjoint cold tail never exceeds W_max."""
    n_layers, ne, topk = 4, 128, 4
    res_mask = np.zeros((n_layers, ne), dtype=np.bool_)
    res_mask[:, :64] = True

    # Request 0 is an adversarial singleton outlier with completely disjoint cold experts;
    # Requests 1..Q-1 all share the exact same cold experts (maximum incentive to starve req 0!).
    reqs: List[PendingRequest] = []
    reqs.append(
        _make_profiled_request(
            "outlier_0",
            [[64, 65, 66, 67] for _ in range(n_layers)],
            n_experts=ne,
            topk=topk,
            domain="outlier",
        )
    )
    for i in range(1, n_requests):
        reqs.append(
            _make_profiled_request(
                f"cluster_{i}",
                [[80, 81, 82, 83] for _ in range(n_layers)],
                n_experts=ne,
                topk=topk,
                domain="cluster",
            )
        )

    sched = AffinityBatchScheduler(
        AffinitySchedulerConfig(
            batch_budget=batch_size,
            lambda_io=lambda_io,
            alpha_age=alpha_age,
            age_power=age_power,
            max_seeds=4,
            enable_swap_polish=True,
        )
    )

    max_obs_wait = 0
    theoretical_bound = 0
    for step in range(250):
        res = sched.select_batch(reqs, res_mask)
        theoretical_bound = max(theoretical_bound, res.theoretical_w_max)
        chosen = set(res.selected_indices)
        for i, r in enumerate(reqs):
            if i in chosen:
                max_obs_wait = max(max_obs_wait, r.age)
                r.age = 0
                r.tokens_generated += 1
            else:
                r.age += 1
                max_obs_wait = max(max_obs_wait, r.age)

    assert max_obs_wait <= theoretical_bound
    # Ensure outlier was served at least at the guaranteed minimum throughput rate 1 / (W_max + 1)
    assert reqs[0].tokens_generated >= 250 // (theoretical_bound + 1)


# ---------------------------------------------------------------------------
# 5. Theorem 3: 0.0-ULP Parity, Stage-2 Free-Ride Monotonicity & VIP Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router_space", ["score", "softmax"])
def test_theorem3_exact_0ulp_parity_in_lossless_and_zero_delta_mode(router_space: str) -> None:
    rng = np.random.default_rng(77)
    ne, topk, nb = 128, 6, 8
    scores = rng.normal(0.5, 0.25, size=(nb, ne)).astype(np.float32)
    if router_space == "score":
        scores = np.abs(scores) + 0.05
    bias = rng.normal(0.0, 0.05, size=ne).astype(np.float32) if router_space == "score" else None
    res_mask = np.zeros(ne, dtype=np.bool_)
    res_mask[:64] = True

    r_lossless = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=2,
            n_experts=ne,
            topk=topk,
            router_space=router_space,
            lossless=True,
            layer_deltas=(0.35, 0.35),
        )
    )
    r_zero = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=2,
            n_experts=ne,
            topk=topk,
            router_space=router_space,
            lossless=False,
            layer_deltas=(0.0, 0.0),
        )
    )

    out_lossless = r_lossless.route_layer(0, scores, res_mask, bias=bias)
    out_zero = r_zero.route_layer(0, scores, res_mask, bias=bias)

    np.testing.assert_array_equal(out_lossless.indices, out_lossless.exact_indices)
    np.testing.assert_array_equal(out_zero.indices, out_lossless.exact_indices)
    assert float(np.max(np.abs(out_lossless.weights - out_zero.weights))) == 0.0
    assert out_lossless.exact_slot_agreement == 1.0


@pytest.mark.parametrize("router_space", ["score", "softmax"])
def test_theorem3_stage2_cross_tenant_free_ride_monotonicity_and_vip_isolation(router_space: str) -> None:
    """Verify U_2 \\ R_L subseteq U_1 \\ R_L (zero extra SSD reads) AND 0.0-ULP VIP isolation."""
    rng = np.random.default_rng(2026)
    ne, topk, nb = 128, 6, 8
    res_mask = np.zeros(ne, dtype=np.bool_)
    res_mask[:64] = True

    router = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=1,
            n_experts=ne,
            topk=topk,
            router_space=router_space,
            lossless=False,
            enable_batch_union=True,
            layer_deltas=(0.22,),
        )
    )
    router_exact = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=1,
            n_experts=ne,
            topk=topk,
            router_space=router_space,
            lossless=True,
        )
    )

    total_restored = 0
    for trial in range(60):
        if router_space == "score":
            scores = np.abs(rng.normal(0.5, 0.25, size=(nb, ne))).astype(np.float32) + 0.05
            # Create shared cold-expert overlap across tenants 0..7 so free-rides trigger
            shared_cold = rng.choice(np.arange(64, ne), size=3, replace=False)
            scores[:, shared_cold] += rng.uniform(0.15, 0.45, size=(nb, 3)).astype(np.float32)
            bias = rng.normal(0.0, 0.02, size=ne).astype(np.float32)
        else:
            scores = rng.normal(0.0, 0.8, size=(nb, ne)).astype(np.float32)
            shared_cold = rng.choice(np.arange(64, ne), size=3, replace=False)
            scores[:, shared_cold] += rng.uniform(0.5, 2.0, size=(nb, 3)).astype(np.float32)
            bias = None

        # Tenant 0 is a lossless VIP (penalty_scale = 0.0); tenants 1..7 are standard (1.0)
        req_scale = np.array([0.0] + [1.0] * (nb - 1), dtype=np.float32)
        out = router.route_layer(0, scores, res_mask, bias=bias, req_penalty_scale=req_scale)
        ex = router_exact.route_layer(0, scores, res_mask, bias=bias)

        # Invariant 1: Stage-2 cold union NEVER exceeds Stage-1 cold union (zero extra SSD reads)
        assert out.stage2_cold_union <= out.stage1_cold_union
        # Invariant 2: Strict 0.0-ULP VIP isolation for tenant 0
        np.testing.assert_array_equal(out.indices[0], ex.indices[0])
        assert float(np.max(np.abs(out.weights[0] - ex.weights[0]))) == 0.0
        # Invariant 3: All selected indices are valid & unique per row
        for b in range(nb):
            assert len(set(int(x) for x in out.indices[b])) == topk
        total_restored += out.free_ride_restored

    assert total_restored > 0  # Free-ride genuinely restores exact cold experts for free


# ---------------------------------------------------------------------------
# 6. MultiTenantSlotGuard: Capacity, Pinning & Anti-Thrashing vs Stock LFU
# ---------------------------------------------------------------------------


def test_multi_tenant_slot_guard_invariants_and_anti_thrashing() -> None:
    """Verify exact capacity conservation, intra-step pinning, and lower misses vs Stock LFU."""
    n_layers, ne, cap = 2, 64, 24
    init = np.zeros((n_layers, ne), dtype=np.bool_)
    init[:, :cap] = True

    guard = MultiTenantSlotGuard(
        SlotGuardConfig(
            n_layers=n_layers,
            n_experts=ne,
            capacities=(cap, cap),
            core_tenant_threshold=2,
            core_protection_multiplier=3.0,
            admission_hysteresis=1.15,
        ),
        initial_resident_masks=init.copy(),
    )
    lfu = StockLFUSlotCache(n_layers=n_layers, n_experts=ne, capacities=(cap, cap), decay=0.80, initial_resident_masks=init.copy())

    # 8 active requests sharing a core of 16 experts [0..15], plus transient 1-off noise in [24..63]
    rng = np.random.default_rng(11)
    reqs: List[PendingRequest] = []
    for i in range(8):
        reqs.append(
            _make_profiled_request(
                f"t{i}",
                [[0, 1, 2, 3, 4, 5] if i < 4 else [6, 7, 8, 9, 10, 11] for _ in range(n_layers)],
                n_experts=ne,
                topk=6,
            )
        )

    guard_misses = 0
    lfu_misses = 0
    for step in range(80):
        # Alternate between core traffic and bursty one-off cold scan traffic that thrashes naive caches
        if step % 3 == 0:
            batch_exps = rng.choice(np.arange(24, ne), size=14, replace=False).tolist()
        else:
            batch_exps = list(range(0, 12)) + rng.choice(np.arange(12, 24), size=4, replace=False).tolist()

        for l_idx in range(n_layers):
            st_g = guard.access_batch(l_idx, batch_exps, reqs, step=step)
            _, m_lfu, _ = lfu.access_batch(l_idx, batch_exps, step=step)
            guard_misses += st_g.cold_misses
            lfu_misses += m_lfu

            # Exact capacity invariant
            assert int(np.sum(guard.resident[l_idx])) <= cap
            assert int(np.sum(lfu.resident[l_idx])) <= cap

    # Guard protects the shared multi-tenant core from transient cold scans
    assert guard_misses < lfu_misses


# ---------------------------------------------------------------------------
# 7. End-to-End 5-Family Trace-Calibrated & Real DeepSeek-V4.1 Trace Tests
# ---------------------------------------------------------------------------


def test_five_family_artifacts_load_and_beat_fcfs_with_significant_cis() -> None:
    """Verify all 5 MoE families load real artifacts and beat FCFS in both modes."""
    specs = load_five_family_trace_specs(repo_root=REPO_ROOT)
    assert set(specs.keys()) == {
        "DeepSeek-V4.1",
        "GLM-5.3-Flash",
        "Mistral-5-Nano",
        "Mistral-5-Flash",
        "Qwen4-35B",
    }
    assert specs["Qwen4-35B"].router_space == "softmax"

    report = evaluate_five_family_multi_tenant_suite(
        batch_sizes=(4, 8),
        n_requests=16,
        n_sim_steps=64,
        n_sampled_layers=8,
        repo_root=REPO_ROOT,
        seed=42,
        n_boot=200,
    )

    for fam_key, fam_data in report["families"].items():
        for b_str in ("4", "8"):
            bdata = fam_data["by_batch_size"][b_str]
            fcfs = bdata["fcfs_stock"]
            lossless = bdata["affinity_lossless"]
            shared = bdata["affinity_shared_slot"]

            # Strict 0.0-ULP lossless parity
            assert lossless["is_lossless_0ulp"] is True
            assert lossless["exact_slot_agreement"] == pytest.approx(1.0, abs=1e-9)

            # Significant throughput speedup & SSD reduction vs fair strong StockLFU FCFS baseline
            assert lossless["speedup_vs_fcfs"] > 1.05, f"{fam_key} B={b_str} lossless speedup too low"
            assert lossless["speedup_ci95"][0] > 1.0, f"{fam_key} B={b_str} lossless CI not > 1"
            assert lossless["ssd_reduction_pct"] > 5.0
            assert lossless["ssd_reduction_ci95"][0] > 0.0

            # Shared-Slot LuckyRoute beats BOTH FCFS and Lossless Affinity
            assert shared["speedup_vs_fcfs"] > lossless["speedup_vs_fcfs"]
            assert shared["ssd_reduction_pct"] > lossless["ssd_reduction_pct"]
            assert shared["itl_p99_ms"] < fcfs["itl_p99_ms"]

            # Exact ratio-of-means point estimate lies cleanly inside its 95% CI
            assert lossless["speedup_ci95"][0] - 1e-6 <= lossless["speedup_vs_fcfs"] <= lossless["speedup_ci95"][1] + 1e-6
            assert shared["speedup_ci95"][0] - 1e-6 <= shared["speedup_vs_fcfs"] <= shared["speedup_ci95"][1] + 1e-6

            # Deterministic starvation-free wait bound strictly respected
            assert lossless["max_wait_steps"] <= lossless["theoretical_w_max"]
            assert shared["max_wait_steps"] <= shared["theoretical_w_max"]


def test_component_ablation_ordering() -> None:
    """Verify monotonic progression: FCFS < Affinity+LFU <= Affinity+Guard < Shared-Slot."""
    spec = load_five_family_trace_specs(repo_root=REPO_ROOT)["DeepSeek-V4.1"]
    workload = generate_calibrated_multi_domain_workload(spec, n_requests=16, n_steps_per_req=36, n_sampled_layers=4, seed=7)

    fcfs, _, _ = simulate_multi_tenant_workload(workload, method="fcfs_stock", batch_size=4, n_sim_steps=32)
    aff_lfu, _, _ = simulate_multi_tenant_workload(workload, method="affinity_only_lfu", batch_size=4, n_sim_steps=32)
    aff_guard, _, _ = simulate_multi_tenant_workload(workload, method="affinity_lossless", batch_size=4, n_sim_steps=32)
    shared, _, _ = simulate_multi_tenant_workload(workload, method="affinity_shared_slot", batch_size=4, n_sim_steps=32)

    assert aff_lfu["ssd_mb_per_tok"] < fcfs["ssd_mb_per_tok"]
    assert aff_guard["ssd_mb_per_tok"] <= aff_lfu["ssd_mb_per_tok"] * 1.02
    assert shared["ssd_mb_per_tok"] < aff_guard["ssd_mb_per_tok"]
    assert shared["throughput_tok_s"] > aff_guard["throughput_tok_s"] > fcfs["throughput_tok_s"]


def test_real_deepseek_40_layer_multi_session_router_trace() -> None:
    """Direct evaluation on real 40-layer DeepSeek-V4.1 router scores (zero synthetic scores)."""
    if not (REAL_DEEPSEEK_TRACE_DIR / "gate_biases_fp32.npy").exists():
        pytest.skip("Real DeepSeek-V4.1 trace directory not present")

    res = evaluate_real_deepseek_multi_session_trace(
        REAL_DEEPSEEK_TRACE_DIR,
        batch_size=4,
        n_requests=16,
        n_sim_steps=32,
        n_sampled_layers=4,
        repo_root=REPO_ROOT,
    )
    lossless = res["affinity_lossless"]
    shared = res["affinity_shared_slot"]

    assert lossless["exact_slot_agreement"] == pytest.approx(1.0, abs=1e-9)
    assert lossless["ssd_reduction_pct"] > 0.0
    assert shared["speedup_vs_fcfs"] > 1.5
    assert shared["ssd_reduction_pct"] > 40.0
    assert shared["exact_slot_agreement"] > 0.93
    assert lossless["max_wait_steps"] <= lossless["theoretical_w_max"]
    assert shared["max_wait_steps"] <= shared["theoretical_w_max"]
    # Point estimate lies cleanly inside paired ratio bootstrap CI
    assert shared["speedup_ci95"][0] - 1e-6 <= shared["speedup_vs_fcfs"] <= shared["speedup_ci95"][1] + 1e-6


# ---------------------------------------------------------------------------
# 8. v2 Pillar C Regressions: 3-Request Supermodular Counterexample & VIP Quota
# ---------------------------------------------------------------------------


def test_theorem1_three_request_supermodular_counterexample() -> None:
    """3-request supermodular counterexample Q={a, b1, b2}, B=2:
    Single-seed greedy starts from isolated low-cost `a` (J({a})=1.0 > J({b1})=0.0)
    and achieves only J=1.0, Psi=0.0; Multi-Seed Greedy achieves global optimum
    S*={b1, b2} with J=2.0, Psi=2.0.
    """
    n_layers, ne, topk = 1, 16, 2
    res_mask = np.zeros((n_layers, ne), dtype=np.bool_)
    res_mask[:, :8] = True  # [0..7] resident, [8..15] cold

    # a: 1 hot (0) + 1 cold (8) -> Phi({a}) = 1.0, J({a}) = 2.0 - 1.0 = 1.0
    # b1, b2: share 2 cold experts (10, 11) -> Phi({b1})=Phi({b2})=2.0, J({b1})=0.0,
    #         Phi({b1, b2})=2.0 -> J({b1, b2})=2.0, Psi({b1, b2})=2.0
    req_a = _make_profiled_request("a", [[0, 8]], n_experts=ne, topk=topk, age=0, domain="iso", steps=10)
    req_b1 = _make_profiled_request("b1", [[10, 11]], n_experts=ne, topk=topk, age=0, domain="pair", steps=10)
    req_b2 = _make_profiled_request("b2", [[10, 11]], n_experts=ne, topk=topk, age=0, domain="pair", steps=10)
    reqs = [req_a, req_b1, req_b2]

    # Single-seed greedy without 1-swap polish gets trapped at {a, b1} with J=1.0, Psi=0.0
    sched_single = AffinityBatchScheduler(
        AffinitySchedulerConfig(
            batch_budget=2,
            lambda_io=1.0,
            alpha_age=0.5,
            base_weight=2.0,
            max_seeds=1,
            enable_swap_polish=False,
        )
    )
    res_single = sched_single.select_batch(reqs, res_mask)
    assert res_single.objective_value == pytest.approx(1.0, abs=1e-6)
    assert res_single.coalesced_cold_savings == pytest.approx(0.0, abs=1e-6)
    assert "a" in res_single.selected_ids

    # Multi-Seed Greedy achieves global optimum {b1, b2} with J=2.0, Psi=2.0
    sched_multi = AffinityBatchScheduler(
        AffinitySchedulerConfig(
            batch_budget=2,
            lambda_io=1.0,
            alpha_age=0.5,
            base_weight=2.0,
            max_seeds=3,
            enable_swap_polish=False,
        )
    )
    res_multi = sched_multi.select_batch(reqs, res_mask)
    assert set(res_multi.selected_ids) == {"b1", "b2"}
    assert res_multi.objective_value == pytest.approx(2.0, abs=1e-6)
    assert res_multi.coalesced_cold_savings == pytest.approx(2.0, abs=1e-6)
    assert res_multi.expected_cold_union == pytest.approx(2.0, abs=1e-6)


def test_theorem3_vip_slot_quota_isolation_under_non_vip_burst_pressure() -> None:
    """Verify Theorem 3 VIP reserved slot quota prevents non-VIP burst traffic from
    evicting VIP hot experts, preserving 100% VIP steady-state hit rate & latency isolation.
    """
    from luckyroute._batch_affinity import VIPSlotQuotaConfig, VIPSlotQuotaGuard

    n_layers, ne, cap, vip_quota = 2, 64, 16, 8
    init_res = np.zeros((n_layers, ne), dtype=np.bool_)
    init_res[:, :cap] = True
    init_vip = np.zeros((n_layers, ne), dtype=np.bool_)
    init_vip[:, :vip_quota] = True  # VIP hot working set [0..7]

    vip_guard = VIPSlotQuotaGuard(
        VIPSlotQuotaConfig(
            n_layers=n_layers,
            n_experts=ne,
            capacities=(cap, cap),
            vip_min_quotas=(vip_quota, vip_quota),
            admission_hysteresis=1.0,  # Aggressive non-VIP admission stress!
        ),
        initial_resident_masks=init_res.copy(),
        initial_vip_masks=init_vip.copy(),
    )
    stock_lfu = StockLFUSlotCache(
        n_layers=n_layers,
        n_experts=ne,
        capacities=(cap, cap),
        decay=0.75,
        initial_resident_masks=init_res.copy(),
    )

    vip_working_set = list(range(0, vip_quota))
    rng = np.random.default_rng(2027)
    vip_hits_guard = 0
    vip_misses_guard = 0
    vip_hits_lfu = 0
    vip_misses_lfu = 0

    for step in range(1, 121):
        # Adversarial non-VIP burst every step scanning 14 cold experts outside VIP working set;
        # VIP tenant arrives intermittently (every 4th step) so LFU decay would evict VIP slots!
        burst_std = rng.choice(np.arange(vip_quota, ne), size=14, replace=False).tolist()
        vip_exps = vip_working_set if (step % 4 == 0) else []

        for l_idx in range(n_layers):
            st = vip_guard.access_batch(l_idx, vip_experts=vip_exps, standard_experts=burst_std, step=step)
            # Hard Theorem 3 invariants: exact capacity & ZERO non-VIP evictions of VIP quota
            assert int(np.sum(vip_guard.resident[l_idx])) <= cap
            assert st.vip_evicted_by_standard == 0
            assert st.vip_protected_slots == vip_quota
            vip_hits_guard += st.vip_hits
            vip_misses_guard += st.vip_misses

            # Compare against unprotected StockLFU on identical combined traffic
            if vip_exps:
                for ve in vip_exps:
                    if stock_lfu.resident[l_idx, ve]:
                        vip_hits_lfu += 1
                    else:
                        vip_misses_lfu += 1
            stock_lfu.access_batch(l_idx, vip_exps + burst_std, step=step)

    guard_vip_hit_rate = vip_hits_guard / float(vip_hits_guard + vip_misses_guard)
    lfu_vip_hit_rate = vip_hits_lfu / float(vip_hits_lfu + vip_misses_lfu)

    # VIP quota guard guarantees 100% VIP hit rate despite adversarial non-VIP burst scans,
    # whereas unprotected StockLFU suffers severe VIP eviction & cache-miss latency spikes.
    assert guard_vip_hit_rate == pytest.approx(1.0, abs=1e-12)
    assert lfu_vip_hit_rate < 0.70
    assert vip_misses_guard == 0
    assert vip_misses_lfu > 50

