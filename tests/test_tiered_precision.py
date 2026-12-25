"""Pure-CPU verification suite for 3-Tier Mixed-Precision LuckyRoute.

Verifies:
  1. Exact unified-memory byte-budget conservation across all solver modes.
  2. Closed-form KKT optimality, Break-Even Theorem boundary, shallow 4-bit
     protection, deep 2-bit warm-tail expansion, and zero-shot proxy parity.
  3. Three-tier routing monotonicity (in delta_ssd and delta_2bit) and Stage-2
     Batch-Union zero-extra-SSD-read monotonicity across score & softmax routers.
  4. Strict 0.0-ULP exact identity parity when delta_2bit == 0 and delta_ssd == 0.
  5. Offline Apple Silicon Metal shader compilation (-Wall -Wextra, 0 errors/warnings).
  6. Online Tier-0 / Tier-1 / Tier-2 promotion, demotion, cascade eviction, and
     live dynamic capacity resizing with zero byte-budget drift.
  7. Real-artifact calibration (WikiText-2 FP4 vs oQ2h + generalization traces),
     5-model x 2-platform Pareto dominance, and honest break-even backoff.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from luckyroute.dynamic_router import EntropyGateConfig
from luckyroute.tiered_precision import (
    REPO_ROOT,
    TIER_COLD_SSD,
    TIER_HOT_4BIT,
    TIER_WARM_2BIT,
    ThreeTierExpertCache,
    ThreeTierLuckyRouter,
    TieredAllocatorConfig,
    TieredPrecisionAllocator,
    breakeven_condition_holds,
    build_default_model_specs,
    build_standalone_tiered_metal_source,
    evaluate_real_deepseek_trace,
    load_real_calibration_anchors,
    make_zipf_expert_mass,
    route_three_tier_scores_numpy,
    route_three_tier_softmax_numpy,
    run_hardware_grounded_study,
)

REAL_DEEPSEEK_TRACE_DIR = Path(
    "/Users/jack/.gemini/antigravity/brain/f6f5473f-ffad-43ae-8e20-49451be1e693/scratch/moe_predictor/data"
)


# ---------------------------------------------------------------------------
# 1. Exact Byte-Budget Conservation & KKT Optimality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("byte_ratio", [0.50, 0.55, 0.625])
@pytest.mark.parametrize("resident_frac", [0.35, 0.50, 0.72])
@pytest.mark.parametrize("use_zero_shot", [False, True])
def test_exact_byte_budget_constraint(
    byte_ratio: float,
    resident_frac: float,
    use_zero_shot: bool,
) -> None:
    """sum_L (b_4 * C_{L,4} + b_2 * C_{L,2}) <= B_ram holds strictly across all configs."""
    n_layers = 24
    n_experts = 128
    b4 = 16 * 1024 * 1024
    b2 = int(round(b4 * byte_ratio))
    budget = int(round(n_layers * n_experts * resident_frac)) * b4

    probs = np.tile(make_zipf_expert_mass(n_experts, zipf_alpha=0.80), (n_layers, 1))
    sens = None if use_zero_shot else np.exp(-3.5 * np.linspace(0.0, 1.0, n_layers))

    cfg = TieredAllocatorConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        bytes_per_expert_4bit=b4,
        bytes_per_expert_2bit=b2,
        ram_budget_bytes=budget,
        tau_ssd_ms=3.5,
        tau_deq_ms=0.25,
        lam_latency=0.0022,
        quant_nll_total=0.052827,
        min_4bit_per_layer=8,
        allow_2bit=True,
    )
    plan = TieredPrecisionAllocator(cfg).solve(layer_expert_probs=probs, layer_sensitivity=sens)

    recomputed_bytes = sum(b4 * c4 + b2 * c2 for c4, c2 in zip(plan.cap_4bit, plan.cap_2bit))
    assert recomputed_bytes == plan.ram_used_bytes
    assert recomputed_bytes <= budget
    assert plan.ram_utilization <= 1.0
    # Budget should be tightly utilized (within 1 expert of full budget unless all experts fit)
    if sum(plan.cap_ssd) > 0:
        assert (budget - recomputed_bytes) < b4

    for lid in range(n_layers):
        assert plan.cap_4bit[lid] >= cfg.min_4bit_per_layer
        assert plan.cap_2bit[lid] >= 0
        assert plan.cap_ssd[lid] >= 0
        assert plan.cap_4bit[lid] + plan.cap_2bit[lid] + plan.cap_ssd[lid] == n_experts
        assert plan.delta_2bit[lid] >= 0.0
        assert plan.delta_ssd[lid] >= 0.0
        if plan.cap_ssd[lid] > 0:
            assert plan.delta_2bit[lid] <= plan.delta_ssd[lid] + 1e-12


def test_kkt_optimality_and_shallow_protection() -> None:
    """3-Tier KKT optimum strictly beats 2-tier on the Lagrangian objective, protects
    shallow sensitive layers in 4-bit, packs deep 2-bit tails, and is locally optimal."""
    n_layers = 20
    n_experts = 128
    b4 = 18 * 1024 * 1024
    b2 = int(round(b4 * 0.55))
    budget = int(round(n_layers * n_experts * 0.50)) * b4

    probs = np.tile(make_zipf_expert_mass(n_experts, zipf_alpha=0.82), (n_layers, 1))
    # Strong 100x depth sensitivity decay matching real MoE traces
    sens = np.exp(-4.6 * np.linspace(0.0, 1.0, n_layers))

    common = dict(
        n_layers=n_layers,
        n_experts=n_experts,
        bytes_per_expert_4bit=b4,
        bytes_per_expert_2bit=b2,
        ram_budget_bytes=budget,
        tau_ssd_ms=3.2,
        tau_deq_ms=0.22,
        lam_latency=0.0022,
        quant_nll_total=0.052827,
        min_4bit_per_layer=8,
    )
    plan_2tier = TieredPrecisionAllocator(TieredAllocatorConfig(**common, allow_2bit=False)).solve(
        layer_expert_probs=probs, layer_sensitivity=sens
    )
    plan_3tier = TieredPrecisionAllocator(TieredAllocatorConfig(**common, allow_2bit=True)).solve(
        layer_expert_probs=probs, layer_sensitivity=sens
    )

    # 1. Strictly lower convex objective & strictly lower SSD miss mass than 2-Tier
    assert plan_3tier.objective_value < plan_2tier.objective_value
    assert plan_3tier.expected_tier2_mass < plan_2tier.expected_tier2_mass * 0.70

    # 2. Shallow sensitive layers get strictly higher 4-bit share than deep tolerant layers
    assert plan_3tier.shallow_4bit_share(4) > 0.80
    assert plan_3tier.deep_2bit_share(8) > 0.65
    assert plan_3tier.shallow_4bit_share(4) > (1.0 - plan_3tier.deep_2bit_share(8))

    # 3. Verify KKT discrete local optimality: no feasible single-layer upgrade/downgrade
    #    pair across layers strictly improves the objective beyond rounding slack.
    cdfs = np.zeros((n_layers, n_experts + 1), dtype=np.float64)
    cdfs[:, 1:] = np.cumsum(probs, axis=-1)
    q = np.array(plan_3tier.layer_quant_nll_coeff, dtype=np.float64)
    alloc = TieredPrecisionAllocator(TieredAllocatorConfig(**common, allow_2bit=True))

    u = list(plan_3tier.cap_4bit)
    v = [c4 + c2 for c4, c2 in zip(plan_3tier.cap_4bit, plan_3tier.cap_2bit)]

    def _total_obj(u_vec: list[int], v_vec: list[int]) -> float:
        return sum(alloc._layer_objective_from_uv(cdfs[l], q[l], u_vec[l], v_vec[l])[0] for l in range(n_layers))

    base_obj = _total_obj(u, v)
    # Test all byte-neutral 1-slot transfers of Tier-1 slots between pairs of layers
    for src in range(n_layers):
        if v[src] <= u[src]:
            continue
        for dst in range(n_layers):
            if src == dst or v[dst] >= n_experts:
                continue
            v_try = list(v)
            v_try[src] -= 1
            v_try[dst] += 1
            assert _total_obj(u, v_try) >= base_obj - 1e-6


def test_breakeven_theorem_exact_collapse_when_dequant_exceeds_ssd() -> None:
    """When tau_deq >= (1 - b_2/b_4) * tau_ssd, Break-Even Theorem forces C_{L,2} == 0."""
    # Exact predicate boundary checks
    assert breakeven_condition_holds(q_layer=0.0, tau_deq_ms=0.20, tau_ssd_ms=1.0, byte_ratio=0.55, lam_latency=0.01)
    assert not breakeven_condition_holds(q_layer=0.0, tau_deq_ms=0.45, tau_ssd_ms=1.0, byte_ratio=0.55, lam_latency=0.01)
    assert not breakeven_condition_holds(q_layer=0.005, tau_deq_ms=0.10, tau_ssd_ms=1.0, byte_ratio=0.55, lam_latency=0.01)

    n_layers = 16
    n_experts = 128
    b4 = 2 * 1024 * 1024
    b2 = int(round(b4 * 0.55))
    budget = int(round(n_layers * n_experts * 0.50)) * b4
    probs = np.tile(make_zipf_expert_mass(n_experts, zipf_alpha=0.85), (n_layers, 1))

    # Here (1 - 0.55) * tau_ssd = 0.27 ms < tau_deq = 0.40 ms -> 2-bit NEVER helps!
    cfg = TieredAllocatorConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        bytes_per_expert_4bit=b4,
        bytes_per_expert_2bit=b2,
        ram_budget_bytes=budget,
        tau_ssd_ms=0.60,
        tau_deq_ms=0.40,
        lam_latency=0.0022,
        quant_nll_total=0.052827,
        min_4bit_per_layer=8,
        allow_2bit=True,
    )
    plan = TieredPrecisionAllocator(cfg).solve(layer_expert_probs=probs)
    assert all(not active for active in plan.breakeven_active)
    assert sum(plan.cap_2bit) == 0
    assert plan.expected_tier1_mass == 0.0
    assert plan.expected_quant_nll == 0.0


# ---------------------------------------------------------------------------
# 2. Strict 0.0-ULP Exact Parity & 3-Tier Routing Monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router_space", ["score", "softmax"])
@pytest.mark.parametrize("nb", [1, 5, 12])
@pytest.mark.parametrize("has_tier1", [False, True])
def test_zero_ulp_exact_parity_at_zero_penalty(
    router_space: str,
    nb: int,
    has_tier1: bool,
) -> None:
    """At delta_2bit == 0 and delta_ssd == 0, routing matches exact top-k bit-for-bit (0.0 ULP)."""
    rng = np.random.default_rng(1234 + nb + (100 if router_space == "softmax" else 0))
    ne = 128
    topk = 6

    tier_map = np.full(ne, TIER_COLD_SSD, dtype=np.uint8)
    tier_map[:48] = np.uint8(TIER_HOT_4BIT)
    if has_tier1:
        tier_map[48:96] = np.uint8(TIER_WARM_2BIT)

    router = ThreeTierLuckyRouter(router_space=router_space, use_entropy_gate=True, batch_union=True)

    if router_space == "score":
        scores = rng.uniform(0.05, 1.5, size=(nb, ne)).astype(np.float32)
        bias = rng.normal(0.0, 0.2, size=(ne,)).astype(np.float32)
        idx, weights = router.route(scores, tier_map, delta_2bit=0.0, delta_ssd=0.0, topk=topk, bias=bias)

        # Independent exact baseline
        eff = (scores + bias[None, :]).astype(np.float32)
        ref_idx = np.empty((nb, topk), dtype=np.uint32)
        ref_w = np.empty((nb, topk), dtype=np.float32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            for k in range(topk):
                v = np.where(taken, np.float32(-np.inf), eff[b])
                bi = int(np.argmax(v))
                ref_idx[b, k] = np.uint32(bi)
                taken[bi] = True
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + scores[b, int(ref_idx[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + np.float32(1e-20)))
            for j in range(topk):
                ref_w[b, j] = np.float32(scores[b, int(ref_idx[b, j])] * inv)

        assert np.array_equal(idx, ref_idx)
        assert float(np.max(np.abs(weights - ref_w))) == 0.0
    else:
        logits = rng.normal(0.0, 1.5, size=(nb, ne)).astype(np.float32)
        idx, weights = router.route(logits, tier_map, delta_2bit=0.0, delta_ssd=0.0, topk=topk)

        max_l = np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(np.maximum(logits - max_l, np.float32(-80.0))).astype(np.float32)
        probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        ref_idx = np.empty((nb, topk), dtype=np.uint32)
        ref_w = np.empty((nb, topk), dtype=np.float32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            for k in range(topk):
                v = np.where(taken, np.float32(-np.inf), logits[b])
                bi = int(np.argmax(v))
                ref_idx[b, k] = np.uint32(bi)
                taken[bi] = True
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(ref_idx[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + np.float32(1e-20)))
            for j in range(topk):
                ref_w[b, j] = np.float32(probs[b, int(ref_idx[b, j])] * inv)

        assert np.array_equal(idx, ref_idx)
        assert float(np.max(np.abs(weights - ref_w))) == 0.0


@pytest.mark.parametrize("router_space", ["score", "softmax"])
def test_three_tier_routing_monotonicity_and_batch_union_invariant(router_space: str) -> None:
    """Verify:
      (a) Increasing delta_ssd monotonically decreases Tier-2 SSD selections.
      (b) Increasing delta_2bit (at fixed delta_ssd) monotonically decreases Tier-1 selections.
      (c) Stage-2 Batch-Union NEVER introduces an extra Tier-2 SSD expert beyond Stage 1.
    """
    rng = np.random.default_rng(2026)
    n_tok = 64
    ne = 96
    topk = 6

    tier_map = np.full(ne, TIER_COLD_SSD, dtype=np.uint8)
    tier_map[:32] = np.uint8(TIER_HOT_4BIT)
    tier_map[32:64] = np.uint8(TIER_WARM_2BIT)

    scores = rng.uniform(0.1, 1.2, size=(n_tok, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.15, size=(ne,)).astype(np.float32)
    logits = rng.normal(0.0, 1.2, size=(n_tok, ne)).astype(np.float32)

    # (a) Monotonicity in delta_ssd (single-token mode so no cross-token batch interaction)
    router_single = ThreeTierLuckyRouter(
        router_space=router_space, use_entropy_gate=True, batch_union=False, rank0_scale=1.0
    )
    prev_ssd = n_tok * topk
    for d_ssd in (0.0, 0.05, 0.15, 0.35, 0.70, 1.50):
        ssd_count = 0
        for t in range(n_tok):
            inp = scores[t] if router_space == "score" else logits[t]
            idx, _ = router_single.route(inp, tier_map, delta_2bit=0.05, delta_ssd=d_ssd, topk=topk, bias=bias)
            ssd_count += int(np.sum(tier_map[idx] == np.uint8(TIER_COLD_SSD)))
        assert ssd_count <= prev_ssd
        prev_ssd = ssd_count
    assert prev_ssd < n_tok * topk

    # (b) Monotonicity in delta_2bit (at fixed large delta_ssd)
    prev_t1 = n_tok * topk
    for d_2bit in (0.0, 0.05, 0.15, 0.35, 0.70):
        t1_count = 0
        for t in range(n_tok):
            inp = scores[t] if router_space == "score" else logits[t]
            idx, _ = router_single.route(inp, tier_map, delta_2bit=d_2bit, delta_ssd=1.20, topk=topk, bias=bias)
            t1_count += int(np.sum(tier_map[idx] == np.uint8(TIER_WARM_2BIT)))
        assert t1_count <= prev_t1
        prev_t1 = t1_count

    # (c) Stage-2 Batch-Union Free-Ride Monotonicity: U_2 cap Tier2 subseteq U_1 cap Tier2
    for nb in (2, 5, 10, 16):
        batch_inp = scores[:nb] if router_space == "score" else logits[:nb]
        if router_space == "score":
            idx_s1, _ = route_three_tier_scores_numpy(
                batch_inp, bias, tier_map, delta_2bit=0.08, delta_ssd=0.35, topk=topk, batch_union=False
            )
            idx_s2, _ = route_three_tier_scores_numpy(
                batch_inp, bias, tier_map, delta_2bit=0.08, delta_ssd=0.35, topk=topk, batch_union=True
            )
        else:
            idx_s1, _ = route_three_tier_softmax_numpy(
                batch_inp, tier_map, delta_2bit=0.12, delta_ssd=0.55, topk=topk, batch_union=False
            )
            idx_s2, _ = route_three_tier_softmax_numpy(
                batch_inp, tier_map, delta_2bit=0.12, delta_ssd=0.55, topk=topk, batch_union=True
            )
        ssd_s1 = {int(e) for e in idx_s1.reshape(-1) if int(tier_map[int(e)]) == TIER_COLD_SSD}
        ssd_s2 = {int(e) for e in idx_s2.reshape(-1) if int(tier_map[int(e)]) == TIER_COLD_SSD}
        assert ssd_s2.issubset(ssd_s1), f"Stage-2 added extra SSD reads: {ssd_s2 - ssd_s1}"


# ---------------------------------------------------------------------------
# 3. Offline Apple Silicon Metal Kernel Compilation (-Wall -Wextra)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,ne,topk",
    [
        ("score", 384, 6),
        ("score", 512, 10),
        ("softmax", 256, 8),
    ],
)
def test_metal_three_tier_kernel_offline_compiles_cleanly(kind: str, ne: int, topk: int) -> None:
    """Offline-compile fused 3-tier Metal shaders with zero errors and zero warnings."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available on this host")

    src = build_standalone_tiered_metal_source(
        kind=kind, ne=ne, topk=topk, use_entropy_gate=1, batch_union=1, norm_topk=1
    )
    with tempfile.TemporaryDirectory() as td:
        metal_path = Path(td) / f"three_tier_{kind}.metal"
        air_path = Path(td) / f"three_tier_{kind}.air"
        metal_path.write_text(src)
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-Wall", "-Wextra", "-c", str(metal_path), "-o", str(air_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Metal compilation failed:\n{proc.stderr}"
        assert proc.stderr.strip() == "", f"Metal compilation emitted warnings:\n{proc.stderr}"
        assert air_path.exists() and air_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 4. Online Tier-0 / Tier-1 / Tier-2 Promotion, Demotion & Resizing
# ---------------------------------------------------------------------------


def test_online_three_tier_promotion_demotion_and_resizing() -> None:
    """Verify T2->T1, T1->T0, T2->T0 cascade promotions, demotions, and live resizing
    all preserve exact byte budget at every single step."""
    n_layers = 4
    n_experts = 32
    b4 = 10_000_000
    b2 = 5_500_000
    cap_4 = [8, 8, 6, 6]
    cap_2 = [4, 4, 10, 10]
    budget = sum(b4 * c4 + b2 * c2 for c4, c2 in zip(cap_4, cap_2))

    cache = ThreeTierExpertCache(
        n_layers=n_layers,
        n_experts=n_experts,
        cap_4bit=cap_4,
        cap_2bit=cap_2,
        bytes_per_expert_4bit=b4,
        bytes_per_expert_2bit=b2,
        ram_budget_bytes=budget,
        promote_hysteresis=1.05,
    )
    assert cache.live_bytes == budget

    # 1. Repeatedly activate a Tier-1 warm expert on layer 0 -> should promote to Tier 0
    #    and demote a Tier-0 victim into Tier 1 with zero byte drift!
    warm_expert = 9  # Initially in Tier 1 (indices 8..11)
    assert int(cache.tier_map[0, warm_expert]) == TIER_WARM_2BIT
    for _ in range(25):
        cache.observe_activations(0, [0, 1, 2, warm_expert])
        assert cache.live_bytes <= budget
    assert int(cache.tier_map[0, warm_expert]) == TIER_HOT_4BIT
    assert cache.stats.promotions_t1_to_t0 > 0
    assert cache.stats.demotions_t0_to_t1 > 0

    # 2. Repeatedly activate a cold SSD expert on layer 2 -> should promote into Tier 1
    #    (and eventually Tier 0 via hot promotion / cascade) while evicting a Tier-1 victim to SSD!
    cold_expert = 30  # Initially in Tier 2 SSD (indices 16..31)
    assert int(cache.tier_map[2, cold_expert]) == TIER_COLD_SSD
    for _ in range(30):
        cache.observe_activations(2, [0, 1, cold_expert])
        assert cache.live_bytes <= budget
    assert int(cache.tier_map[2, cold_expert]) in (TIER_WARM_2BIT, TIER_HOT_4BIT)
    assert (cache.stats.promotions_t2_to_t1 + cache.stats.promotions_t2_to_t0) > 0
    assert cache.stats.demotions_t1_to_t2 > 0

    # 3. Verify live dynamic resizing under exact byte budget conservation
    new_c4 = [10, 8, 4, 4]
    new_c2 = [2, 4, 12, 13]
    assert sum(b4 * c4 + b2 * c2 for c4, c2 in zip(new_c4, new_c2)) <= budget
    cache.resize_tiers(new_c4, new_c2)
    assert cache.live_bytes <= budget
    for lid in range(n_layers):
        assert int(np.sum(cache.tier_map[lid] == np.uint8(TIER_HOT_4BIT))) == new_c4[lid]
        assert int(np.sum(cache.tier_map[lid] == np.uint8(TIER_WARM_2BIT))) == new_c2[lid]

    # Over-budget resize must be strictly rejected
    with pytest.raises(ValueError):
        cache.resize_tiers([10, 8, 4, 4], [2, 4, 13, 13])


# ---------------------------------------------------------------------------
# 5. Real-Data Calibration, Multi-Platform Pareto Dominance & Real Trace
# ---------------------------------------------------------------------------


def test_real_calibration_anchors_and_five_model_pareto_study() -> None:
    """Verify real WikiText-2 FP4 vs oQ2h anchor loading and full 5-model x 2-platform study."""
    calib = load_real_calibration_anchors(REPO_ROOT)
    assert abs(calib.fp4_wikitext2_ppl - 2.9953) < 1e-3
    assert abs(calib.oq2h_wikitext2_ppl - 3.1578) < 1e-3
    assert abs(calib.oq2h_delta_ppl_pct - 5.425) < 0.05

    report = run_hardware_grounded_study(REPO_ROOT)
    assert len(report["models"]) == len(build_default_model_specs())

    # Exact byte budget conservation across every model and every method
    for key, entry in report["models"].items():
        for m, res in entry["results"].items():
            assert res.ram_used_gb <= res.ram_budget_gb + 1e-6, f"{key}/{m} exceeded RAM budget"
            assert res.tok_per_sec > 0.0

    # Heavy M2 Ultra flagship models: strict double Pareto dominance over BOTH Uniform 2-bit and 2-Tier
    for heavy_key in ("deepseek_v41_m2ultra", "mistral5_flash_m2ultra"):
        pf = report["models"][heavy_key]["pareto_flags"]
        assert pf["three_tier_dominates_uniform_2bit"], f"Expected Uniform-2bit dominance on {heavy_key}"
        assert pf["three_tier_dominates_two_tier"], f"Expected 2-Tier dominance on {heavy_key}"
        assert pf["three_tier_speedup_vs_two_tier"] > 1.50
        assert pf["three_tier_miss_cut_vs_two_tier_pct"] > 45.0

    # GLM-5.3-Flash: strictly dominates 2-Tier and achieves ~2x speedup over Uniform 2-bit
    glm_pf = report["models"]["glm53_flash_m2ultra"]["pareto_flags"]
    assert glm_pf["three_tier_dominates_two_tier"]
    assert glm_pf["three_tier_speedup_vs_uniform_2bit"] > 1.80
    assert glm_pf["three_tier_miss_cut_vs_two_tier_pct"] > 50.0

    # 64 GB M5 Pro models: strictly dominate Uniform 2-bit (faster AND much better PPL)
    for m5_key in ("mistral5_nano_m5pro_r65", "mistral5_nano_m5pro_r72", "qwen4_35b_m5pro_r48"):
        pf = report["models"][m5_key]["pareto_flags"]
        assert pf["three_tier_dominates_uniform_2bit"], f"Expected Uniform-2bit dominance on {m5_key}"
        r_t3 = report["models"][m5_key]["results"]["three_tier_luckyroute"]
        assert r_t3.shallow_4bit_share_pct >= 99.0

    # Honest break-even boundary (Qwen4-35B @ r=0.85 saturated >98% hit):
    # KKT allocator gracefully shrinks Tier-1 near zero instead of regressing throughput!
    sat_t3 = report["models"]["qwen4_35b_m5pro_r85_breakeven"]["results"]["three_tier_luckyroute"]
    sat_t2 = report["models"]["qwen4_35b_m5pro_r85_breakeven"]["results"]["two_tier_luckyroute"]
    sat_u2 = report["models"]["qwen4_35b_m5pro_r85_breakeven"]["results"]["uniform_2bit_oq2h"]
    assert sat_t3.tier1_active_pct < 1.0
    assert sat_t3.tok_per_sec >= sat_t2.tok_per_sec * 0.995
    assert sat_u2.tok_per_sec < sat_t2.tok_per_sec * 0.80  # Uniform 2-bit regresses badly here!


def test_real_deepseek_40_layer_router_trace_pareto() -> None:
    """Verify 3-Tier Allocator + ThreeTierLuckyRouter on real 40-layer DeepSeek-V4.1 traces."""
    if not REAL_DEEPSEEK_TRACE_DIR.exists():
        pytest.skip("Real DeepSeek-V4.1 validation trace directory not present")

    res = evaluate_real_deepseek_trace(REAL_DEEPSEEK_TRACE_DIR, repo_root=REPO_ROOT, max_tokens=128)
    exact = res["exact_4bit_offload"]
    u2 = res["uniform_2bit_oq2h"]
    t2 = res["two_tier_luckyroute"]
    t3 = res["three_tier_luckyroute"]

    # Shallow layers protected in 4-bit, deep layers pack large 2-bit warm tail
    assert res["shallow_4bit_share_pct"] > 75.0
    assert res["deep_2bit_share_pct"] > 65.0

    # 3-Tier strictly dominates Uniform 2-bit (faster AND >10x less PPL degradation!)
    assert t3["tok_per_sec"] > u2["tok_per_sec"]
    assert t3["delta_ppl_pct"] < u2["delta_ppl_pct"] * 0.15

    # 3-Tier slashes SSD misses >50% vs 2-Tier and speeds up over both Exact and 2-Tier
    assert t3["tier2_ssd_miss_pct"] < t2["tier2_ssd_miss_pct"] * 0.50
    assert t3["tok_per_sec"] > t2["tok_per_sec"]
    assert t3["tok_per_sec"] > exact["tok_per_sec"] * 1.45
