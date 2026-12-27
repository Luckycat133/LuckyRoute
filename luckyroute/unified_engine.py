"""Unified LuckyRoute engine and oMLX runtime adapter."""
from __future__ import annotations

from luckyroute._unified_engine import (
    CommitSpineResult,
    DraftProposal,
    UnifiedEngineConfig,
    UnifiedLuckyRouteEngine,
    UnifiedTelemetrySnapshot,
    VALID_MODES,
    VerifyBatchRoutingResult,
    _greedy_topk_row,
    route_exact_identity_scores_numpy,
    route_exact_identity_softmax_numpy,
    route_unified_tree_entropy_batch_union_numpy,
)
from luckyroute._unified_routing import (
    OMLXUnifiedAdapter,
    _to_numpy_f32,
    _to_numpy_slot_table,
    attach_to_omlx_runtime,
)

__all__ = [
    "VALID_MODES",
    "UnifiedEngineConfig",
    "DraftProposal",
    "VerifyBatchRoutingResult",
    "CommitSpineResult",
    "UnifiedTelemetrySnapshot",
    "_greedy_topk_row",
    "route_exact_identity_scores_numpy",
    "route_exact_identity_softmax_numpy",
    "route_unified_tree_entropy_batch_union_numpy",
    "UnifiedLuckyRouteEngine",
    "_to_numpy_f32",
    "_to_numpy_slot_table",
    "OMLXUnifiedAdapter",
    "attach_to_omlx_runtime",
]
