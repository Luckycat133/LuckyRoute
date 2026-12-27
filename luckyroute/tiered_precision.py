"""Three-Tier Mixed-Precision Expert Caching & Sensitivity-Aware Routing for LuckyRoute.

Co-designs per-layer mixed-precision memory allocation and three-tier cache-aware
routing over unified-memory Apple Silicon systems with NVMe SSD offloading:

  - **Tier 0 (`TIER_HOT_4BIT = 0`)**: Native FP4 / 4-bit Hot RAM
      Zero SSD stall, zero quantization distortion relative to the 4-bit baseline,
      full native 4-bit compute throughput, cost ``b_4`` bytes/expert.
  - **Tier 1 (`TIER_WARM_2BIT = 1`)**: 2-bit Warm RAM (affine 2-bit or Trellis ``oQ2h``)
      Zero SSD stall, compressed footprint ``b_2 = rho * b_4`` bytes/expert
      (``rho in [0.52, 0.625]``), small layer-sensitive quantization KL ``q_L``,
      and modest per-activation 2-bit dequantization compute overhead ``tau_deq``.
  - **Tier 2 (`TIER_COLD_SSD = 2`)**: Native FP4 / 4-bit Cold SSD
      Zero RAM bytes, zero quantization distortion, NVMe SSD read latency
      ``tau_ssd`` per unhidden cold expert miss.

Mathematical Core
-----------------
1. **Closed-Form Separable Convex KKT Allocator (`TieredPrecisionAllocator`)**:
   Under the change of variables ``u_L = C_{L,4}`` (Tier-0 boundary) and
   ``v_L = C_{L,4} + C_{L,2}`` (total RAM boundary, ``0 <= u_L <= v_L <= E``),
   both the exact byte budget
       ``sum_L [ (b_4 - b_2) * u_L + b_2 * v_L ] <= B_ram``
   and the expected quantization-plus-latency objective
       ``sum_L [ beta_L - alpha_L * F_L(u_L) - (beta_L - alpha_L) * F_L(v_L) ]``
   with ``alpha_L = q_L + lam_lat * tau_deq`` and ``beta_L = lam_lat * tau_ssd``
   are strictly convex and separable across layers.

   **Break-Even Theorem**: Layer ``L`` strictly benefits from a non-empty Tier-1
   2-bit Warm RAM buffer (``C_{L,2}^* > 0``) if and only if
       ``tau_deq + q_L / lam_lat < (1 - b_2 / b_4) * tau_ssd``.
   Consequently:
     - High-sensitivity shallow layers (large ``q_L``) automatically satisfy the
       reverse inequality and receive ``C_{L,2}^* = 0`` (100% 4-bit protection).
     - Tolerant deep layers (``q_L -> 0``) pack wide 2-bit warm tails whenever
       ``tau_deq < (1 - rho) * tau_ssd``, cutting SSD misses by 50-80%+ while
       keeping ~80-95% of active compute in fast native 4-bit Tier 0.
     - Tiny-expert or already-saturated caches where ``tau_deq >= (1 - rho) * tau_ssd``
       gracefully collapse to ``C_{L,2}^* = 0`` (exact 2-Tier LuckyRoute).

2. **Three-Tier Entropy-Gated & Batch-Union Router (`ThreeTierLuckyRouter`)**:
   Optimizes the three-tier penalized routing objective:
       ``s'_e(x_t) = s_e(x_t) - r_k * gamma_b * g(x_t, e) * delta_tier(tier_map[e])``
   with ``0 <= delta_{L,2} <= delta_{L,ssd}``, preserving:
     - **0.0-ULP Exact Identity Parity** when ``delta_{L,2} == 0`` and ``delta_{L,ssd} == 0``
       (including ``C_{L,2} == 0``).
     - **Three-Tier Monotonicity** in both ``delta_{L,2}`` and ``delta_{L,ssd}``.
     - **Stage-2 Batch-Union Free-Ride Monotonicity** for speculative verify batches
       (zero extra Tier-2 SSD reads beyond Stage 1).
     - **Fused Single-Threadgroup Apple Silicon Metal Kernels** (``tier_map: uchar [E]``,
       zero global scratch, offline-verifiable via ``xcrun -sdk macosx metal``).

3. **Online Three-Tier Promotion/Demotion Cache (`ThreeTierExpertCache`)**:
   Deterministic LRFU-with-hysteresis cache supporting zero-byte-drift cascade
   promotions and demotions across Tier 0 / Tier 1 / Tier 2 plus dynamic live
   capacity resizing under exact byte-budget conservation.

All core algorithms and benchmarks run purely on CPU (NumPy + stdlib). MLX is
imported lazily only inside optional GPU dispatch wrappers.
"""
from __future__ import annotations

from luckyroute._tiered_types import (
    TIER_COLD_SSD,
    TIER_HOT_4BIT,
    TIER_WARM_2BIT,
    HARDWARE_PLATFORMS,
    HardwarePlatformSpec,
    ModelTierSpec,
    QuantizationCalibration,
    REPO_ROOT,
    build_default_model_specs,
    load_layer_sensitivity_from_artifact,
    load_real_calibration_anchors,
)
from luckyroute._tiered_allocator import (
    TierAllocationPlan,
    TieredAllocatorConfig,
    TieredPrecisionAllocator,
    breakeven_condition_holds,
    make_zipf_expert_mass,
)
from luckyroute._tiered_metal import (
    TIERED_SCORE_METAL_SRC,
    TIERED_SOFTMAX_METAL_SRC,
    _three_tier_score_metal_kernel,
    _three_tier_softmax_metal_kernel,
    build_standalone_tiered_metal_source,
    route_three_tier_metal,
)
from luckyroute._tiered_router import (
    ThreeTierLuckyRouter,
    route_three_tier_scores_numpy,
    route_three_tier_softmax_numpy,
)
from luckyroute._tiered_cache import (
    ThreeTierExpertCache,
    TierTransitionStats,
)
from luckyroute._tiered_eval import (
    MethodEvaluationResult,
    _expected_accepted_tokens,
    _expected_batch_unique_cold_experts,
    _routing_substitution_effect,
    evaluate_model_strategy,
    evaluate_real_deepseek_trace,
    run_hardware_grounded_study,
)

__all__ = [
    "TIER_HOT_4BIT",
    "TIER_WARM_2BIT",
    "TIER_COLD_SSD",
    "HardwarePlatformSpec",
    "QuantizationCalibration",
    "ModelTierSpec",
    "HARDWARE_PLATFORMS",
    "load_real_calibration_anchors",
    "load_layer_sensitivity_from_artifact",
    "build_default_model_specs",
    "TieredAllocatorConfig",
    "TierAllocationPlan",
    "make_zipf_expert_mass",
    "breakeven_condition_holds",
    "TieredPrecisionAllocator",
    "route_three_tier_scores_numpy",
    "route_three_tier_softmax_numpy",
    "ThreeTierLuckyRouter",
    "TIERED_SCORE_METAL_SRC",
    "TIERED_SOFTMAX_METAL_SRC",
    "build_standalone_tiered_metal_source",
    "route_three_tier_metal",
    "TierTransitionStats",
    "ThreeTierExpertCache",
    "MethodEvaluationResult",
    "evaluate_model_strategy",
    "run_hardware_grounded_study",
    "evaluate_real_deepseek_trace",
]
