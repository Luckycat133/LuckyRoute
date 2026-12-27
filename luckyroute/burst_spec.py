"""Cache-Aware Burst, Tree, and Suffix-Automaton Speculative Decoding for Offloaded MoEs.

Thin facade preserving 100% of public and internal exports while delegating
implementations to cohesive submodules under ``luckyroute._burst_*``.
"""

from __future__ import annotations

from ._burst_controller import (
    AdaptiveBurstController,
    BurstControllerConfig,
    BurstDecision,
    MoEHardwareProfile,
    expected_cold_union_per_layer,
    expected_tokens_accepted,
    expected_total_cold_union,
    predict_cycle_metrics,
)
from ._burst_router_metal import (
    HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC,
    HOTROUTE_TREE_BATCH_UNION_SRC,
    _softmax_tree_batch_union_metal_kernel,
    _tree_batch_union_metal_kernel,
    build_tree_metal_source,
    route_softmax_tree_batch_union_metal,
    route_tree_batch_union_metal,
)
from ._burst_router_numpy import (
    TreeBatchUnionRouter,
    _select_topk_with_tiebreak,
    make_branch_confidence_scale,
    make_tree_depth_scale,
    route_softmax_tree_batch_union_numpy,
    route_tree_batch_union_numpy,
)
from ._burst_sam import (
    SAMDraftMatch,
    SuffixAutomatonDrafter,
    _SAMState,
    fuse_sam_and_mtp_alphas,
)
from ._burst_sim import (
    MODEL_PROFILES,
    StrategySimResult,
    WorkloadRegime,
    simulate_all_families,
    simulate_family_regime,
)
from ._burst_tree_pruner import (
    CacheGuidedTreePruner,
    DraftTreeNode,
    PrunedTreePlan,
    predict_node_cold_experts_from_head2,
)

__all__ = [
    "AdaptiveBurstController",
    "BurstControllerConfig",
    "BurstDecision",
    "CacheGuidedTreePruner",
    "DraftTreeNode",
    "HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC",
    "HOTROUTE_TREE_BATCH_UNION_SRC",
    "MODEL_PROFILES",
    "MoEHardwareProfile",
    "PrunedTreePlan",
    "SAMDraftMatch",
    "StrategySimResult",
    "SuffixAutomatonDrafter",
    "TreeBatchUnionRouter",
    "WorkloadRegime",
    "build_tree_metal_source",
    "expected_cold_union_per_layer",
    "expected_tokens_accepted",
    "expected_total_cold_union",
    "fuse_sam_and_mtp_alphas",
    "make_branch_confidence_scale",
    "make_tree_depth_scale",
    "predict_cycle_metrics",
    "predict_node_cold_experts_from_head2",
    "route_softmax_tree_batch_union_metal",
    "route_softmax_tree_batch_union_numpy",
    "route_tree_batch_union_metal",
    "route_tree_batch_union_numpy",
    "simulate_all_families",
    "simulate_family_regime",
]
