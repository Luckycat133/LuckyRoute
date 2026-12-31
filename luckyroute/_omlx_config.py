"""Runtime configuration, environment flags and lazy MLX imports."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._dynamic_gates import EntropyGateConfig

_DLR_PAIR_W1_RE = re.compile(r"^dlr_L(\d+)_to_L(\d+)_w1$")

# Opt-in LuckyRoute vNext environment flags (all default "0" for 100% backwards compatibility)
ENV_ENTROPY_GATE = "OMLX_HOTROUTE_ENTROPY_GATE"
ENV_ZERO_SHOT_ONLINE = "OMLX_HOTROUTE_ZERO_SHOT_ONLINE"
ENV_CLIQUE_PREFETCH = "OMLX_HOTROUTE_CLIQUE_PREFETCH"
ENV_ELASTIC_K = "OMLX_HOTROUTE_ELASTIC_K"
ENV_PREFILL_BYPASS_NB = "OMLX_HOTROUTE_PREFILL_BYPASS_NB"
ENV_CAUSAL_UNION = "OMLX_HOTROUTE_CAUSAL_UNION"

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})
_OFF_PROFILES = frozenset({"", "off", "none", "0", "exact"})

PREFILL_BATCH_THRESHOLD = 16

_MLX_CACHE: Dict[str, Any] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in _TRUTHY_ENV:
        return True
    if val in _FALSY_ENV:
        return False
    return default


def _is_mx_array(obj: Any) -> bool:
    return obj is not None and type(obj).__module__.startswith("mlx")


def _get_mx() -> Any:
    mod = _MLX_CACHE.get("mx")
    if mod is None:
        import mlx.core as mx

        _MLX_CACHE["mx"] = mx
        mod = mx
    return mod


def _get_nn() -> Any:
    mod = _MLX_CACHE.get("nn")
    if mod is None:
        import mlx.nn as nn

        _MLX_CACHE["nn"] = nn
        mod = nn
    return mod


def _get_metal_kernels() -> Tuple[Any, Any, Any, Any, Any]:
    fns = _MLX_CACHE.get("metal_kernels")
    if fns is None:
        from importlib import import_module

        _pkg = __package__ or (__spec__.parent if __spec__ is not None else "luckyroute")
        _dyn = import_module(f"{_pkg}.dynamic_router")
        _mk = import_module(f"{_pkg}.metal_kernels")
        route_entropy_gated_batch_union_metal = _dyn.route_entropy_gated_batch_union_metal
        route_softmax_entropy_gated_batch_union_metal = _dyn.route_softmax_entropy_gated_batch_union_metal
        route_batch_union_metal = _mk.route_batch_union_metal
        route_elastic_batch_union_metal = _mk.route_elastic_batch_union_metal
        route_softmax_batch_union_metal = _mk.route_softmax_batch_union_metal

        fns = (
            route_batch_union_metal,
            route_softmax_batch_union_metal,
            route_entropy_gated_batch_union_metal,
            route_softmax_entropy_gated_batch_union_metal,
            route_elastic_batch_union_metal,
        )
        _MLX_CACHE["metal_kernels"] = fns
    return fns


@dataclass
class HotRouteConfig:
    mode: str = "off"  # off | prefetch | uniform | calibrated
    deltas: Optional[List[float]] = None  # len == n_layers
    redundancy_alpha: float = 0.0  # 0.0 = pure delta_L; >0 modulates by expert similarity to live R_L
    use_head2: bool = True
    head2_weights_path: Optional[Path] = None
    head2_manifest_path: Optional[Path] = None
    # MoE-Spec-inspired speculative verify-batch co-design
    batch_union: bool = False  # 2-stage batch-union free-ride routing when nb > 1
    causal_batch_union: bool = False  # strict causal prefix union (first_pos[e] <= b)
    prefill_bypass_threshold: int = PREFILL_BATCH_THRESHOLD  # bypass penalty/union when nb > threshold (<=0 disables)
    spec_anchor_scale: float = 0.85  # lighter penalty on guaranteed anchor token b=0
    spec_pos_slope: float = 0.15  # incremental penalty slope per speculative draft position b>=1
    # Rank-aware protection (e.g. [0.6, 1.0, 1.0, 1.0, 1.0, 1.0] protects dominant rank-0 expert)
    rank_scales: Optional[List[float]] = None
    # Optional per-layer rank-0 scale (e.g. protect rank-0 strongly on L00-L15, relax on L24-L39)
    rank0_scales: Optional[List[float]] = None
    # Optional Head 2 source-layer cap (None = all layers; e.g. 20 focuses DLR on shallow/boundary layers)
    head2_max_src_layer: Optional[int] = None
    # Optional sensitivity-co-designed per-layer slot capacities @ 0.50 (sum=7680, Head 0) [legacy alias]
    caps_050: Optional[List[int]] = None
    # Model-agnostic Head 0 per-layer capacities & model metadata
    caps: Optional[List[int]] = None
    caps_resident_fraction: Optional[float] = None
    model_type: str = "deepseek_v41"
    model_name: str = ""
    n_experts: int = 0
    topk: int = 0
    score_func: str = "sqrtsoftplus"
    penalty_space: str = "score"
    # Opt-in layer-aware speculative position scaling (flat 1.0 on shallow layers, gentle capped slope on deep)
    layer_aware_spec_slope: bool = False
    # Opt-in online shift-aware deep-layer penalty boost (strictly deep layers only; never perturbs shallow)
    adaptive_shift_boost: bool = False
    # Opt-in LuckyRoute vNext modes (None -> reads corresponding env flag, which defaults to "0"/False)
    entropy_gate: Optional[bool] = None
    entropy_gate_cfg: Optional[EntropyGateConfig] = None
    zero_shot_online: Optional[bool] = None
    online_target_miss_rate: Optional[float] = None
    online_lam_miss_init: float = 0.15
    online_rebalance_interval: int = 4
    online_empty_slot_exact_warmup: bool = True
    clique_prefetch: Optional[bool] = None
    clique_prefetch_k: int = 2
    clique_prefetch_threshold: float = 0.50
    clique_markov_weight: float = 0.45
    clique_track_horizon2: bool = True
    clique_evict_weight: float = 0.85
    clique_switch_boost_mult: float = 2.0
    # Opt-in 3-Action Elastic-K (Fetch / Substitute / Drop) routing (default False / "0")
    elastic_k: Optional[bool] = None
    elastic_k_min_deep: int = 4
    elastic_shallow_protected_layers: int = 10
    elastic_lam_ssd: float = 0.08
    elastic_lam_ram: float = 0.015
    elastic_max_drop_weight: float = 0.14

