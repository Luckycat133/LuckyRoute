"""Three-tier mixed-precision expert caching and sensitivity-aware routing facade."""
from __future__ import annotations

from luckyroute._tiered_types import (
    TIER_COLD_SSD, TIER_HOT_4BIT, TIER_WARM_2BIT, HARDWARE_PLATFORMS,
    HardwarePlatformSpec, ModelTierSpec, QuantizationCalibration, REPO_ROOT,
    build_default_model_specs, load_layer_sensitivity_from_artifact, load_real_calibration_anchors,
)
from luckyroute._tiered_allocator import (
    TierAllocationPlan, TieredAllocatorConfig, TieredPrecisionAllocator,
    breakeven_condition_holds, make_zipf_expert_mass,
)
from luckyroute._tiered_metal import (
    TIERED_SCORE_METAL_SRC, TIERED_SOFTMAX_METAL_SRC, _three_tier_score_metal_kernel,
    _three_tier_softmax_metal_kernel, build_standalone_tiered_metal_source, route_three_tier_metal,
)
from luckyroute._tiered_router import (
    ThreeTierLuckyRouter, route_three_tier_scores_numpy, route_three_tier_softmax_numpy,
)
from luckyroute._tiered_cache import ThreeTierExpertCache, TierTransitionStats
from luckyroute._tiered_eval import (
    MethodEvaluationResult, _expected_accepted_tokens, _expected_batch_unique_cold_experts,
    _routing_substitution_effect, evaluate_model_strategy, evaluate_real_deepseek_trace,
    run_hardware_grounded_study,
)

__all__ = [
    "TIER_HOT_4BIT", "TIER_WARM_2BIT", "TIER_COLD_SSD", "HardwarePlatformSpec",
    "QuantizationCalibration", "ModelTierSpec", "HARDWARE_PLATFORMS", "load_real_calibration_anchors",
    "load_layer_sensitivity_from_artifact", "build_default_model_specs", "TieredAllocatorConfig",
    "TierAllocationPlan", "make_zipf_expert_mass", "breakeven_condition_holds", "TieredPrecisionAllocator",
    "route_three_tier_scores_numpy", "route_three_tier_softmax_numpy", "ThreeTierLuckyRouter",
    "TIERED_SCORE_METAL_SRC", "TIERED_SOFTMAX_METAL_SRC", "build_standalone_tiered_metal_source",
    "route_three_tier_metal", "TierTransitionStats", "ThreeTierExpertCache", "MethodEvaluationResult",
    "evaluate_model_strategy", "run_hardware_grounded_study", "evaluate_real_deepseek_trace",
]

