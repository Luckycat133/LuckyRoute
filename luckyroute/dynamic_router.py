"""Dynamic entropy and margin gating for LuckyRoute."""
from __future__ import annotations

from luckyroute._dynamic_gates import (
    EntropyGateConfig,
    EntropyGatedLuckyRoute,
    MarginGateConfig,
    MarginGatedLuckyRoute,
    _greedy_topk_select_row,
    compute_entropy_concentration_gate,
    compute_margin_gate,
    compute_normalized_entropy,
    compute_softmax_entropy_gate,
    route_entropy_gated_batch_union_numpy,
    route_margin_gated_batch_union_numpy,
    route_softmax_entropy_gated_batch_union_numpy,
)

_METAL_EXPORTS = {
    "HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC",
    "HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC",
    "_entropy_gated_batch_union_metal_kernel",
    "_softmax_entropy_gated_batch_union_metal_kernel",
    "build_standalone_metal_source",
    "route_entropy_gated_batch_union_metal",
    "route_softmax_entropy_gated_batch_union_metal",
}

__all__ = [
    "EntropyGateConfig",
    "MarginGateConfig",
    "compute_normalized_entropy",
    "compute_entropy_concentration_gate",
    "compute_softmax_entropy_gate",
    "compute_margin_gate",
    "_greedy_topk_select_row",
    "route_entropy_gated_batch_union_numpy",
    "route_softmax_entropy_gated_batch_union_numpy",
    "route_margin_gated_batch_union_numpy",
    "EntropyGatedLuckyRoute",
    "MarginGatedLuckyRoute",
    "HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC",
    "HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC",
    "build_standalone_metal_source",
    "_entropy_gated_batch_union_metal_kernel",
    "route_entropy_gated_batch_union_metal",
    "_softmax_entropy_gated_batch_union_metal_kernel",
    "route_softmax_entropy_gated_batch_union_metal",
]


def __getattr__(name: str):
    if name in _METAL_EXPORTS:
        from importlib import import_module

        mod = import_module("luckyroute._dynamic_metal")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
