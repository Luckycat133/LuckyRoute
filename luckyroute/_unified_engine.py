"""Unified LuckyRoute Runtime Engine.

Composes LuckyRoute's algorithmic and systems primitives into a single,
declarative, pure-CPU-verifiable runtime engine with three operating modes:

  1. ``mode="calibrated"``:
     Offline-calibrated per-layer RAM capacities + Token-Adaptive
     ``EntropyGatedLuckyRoute`` + 2-Stage Batch-Union Free-Ride routing +
     multi-horizon lookahead prefetching.

  2. ``mode="zero_shot_online"``:
     Zero offline calibration: ``ZeroShotSensitivityProxy`` +
     ``OnlineSelfCalibratingLuckyRoute`` (Primal-Dual Entropic Mirror Descent
     with exact KL box-simplex projection and Hamilton slot rounding) +
     ``CoActivationCliqueCache`` (O(1) sparse heavy-hitter cross-layer clique
     eviction & Empirical-Bayes Noisy-OR prefetching) +
     ``EntropyGatedLuckyRoute``.

  3. ``mode="burst_co_design"``:
     Full end-to-end co-design combining ``OnlineSelfCalibratingLuckyRoute``
     (or calibrated profiles) + ``CoActivationCliqueCache`` +
     ``EntropyGatedLuckyRoute`` + ``SuffixAutomatonDrafter`` +
     ``AdaptiveBurstController`` + ``CacheGuidedTreePruner`` +
     ``TreeBatchUnionRouter`` (supporting up to ``NB <= 16`` tree/burst nodes).

Key Invariants
--------------
- **Strict 0.0-ULP Identity Mode**: When ``enabled=False`` (or when a layer's
  cold penalty is ``0.0``), routing selects exact unperturbed top-k experts
  with exact unperturbed weight normalization (``max_abs_diff == 0.0``).
- **Empty-Slot Exact Warmup Guard**: While a layer's resident slot count is
  below its target capacity during cold boot, routing stays exact (zero cold
  penalty) so cold caches populate without speculative acceptance collapse.
- **Exact Slot Budget Conservation**: ``sum(capacities) == total_slots`` and
  ``cap_lo <= capacities[L] <= cap_hi`` hold after every initialization and
  online capacity rebalance.
- **Stage-2 Batch-Union Free-Ride Monotonicity**: For every verify batch or
  draft tree, Stage-2 free-riding never introduces a single extra cold expert
  read beyond Stage 1 (``U_2 \\ R_L subseteq U_1 \\ R_L``).
- **Zero-GPU / Pure CPU Portability**: All core routines run on CPU NumPy
  with zero MLX import requirement; ``attach_to_omlx_runtime`` provides a
  clean drop-in adapter for live Apple Silicon ``omlx`` runtimes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute.burst_spec import (
    MODEL_PROFILES,
    AdaptiveBurstController,
    BurstControllerConfig,
    BurstDecision,
    CacheGuidedTreePruner,
    DraftTreeNode,
    MoEHardwareProfile,
    PrunedTreePlan,
    SAMDraftMatch,
    SuffixAutomatonDrafter,
    TreeBatchUnionRouter,
    make_branch_confidence_scale,
    make_tree_depth_scale,
    predict_node_cold_experts_from_head2,
)
from luckyroute.dynamic_router import (
    EntropyGateConfig,
    EntropyGatedLuckyRoute,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from luckyroute.online_luckyroute import (
    CoActivationCliqueCache,
    CoActivationCliqueConfig,
    OnlineLuckyRouteConfig,
    OnlineSelfCalibratingLuckyRoute,
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
    hamilton_round_capacities,
    project_box_simplex_kl,
)

VALID_MODES = ("calibrated", "zero_shot_online", "burst_co_design")


@dataclass(frozen=True)
class UnifiedEngineConfig:
    """Declarative configuration for ``UnifiedLuckyRouteEngine``."""

    n_layers: int
    n_experts: int
    topk: int
    total_slots: int
    cap_lo: int
    cap_hi: int
    mode: str = "burst_co_design"  # calibrated | zero_shot_online | burst_co_design
    enabled: bool = True
    router_space: str = "score"  # score | softmax
    model_name: str = "CustomMoE"
    decoder_block_indices: Optional[Tuple[int, ...]] = None
    n_decoder_blocks: Optional[int] = None
    # Calibrated profile inputs (used in calibrated mode or optional burst_co_design)
    calibrated_capacities: Optional[Tuple[int, ...]] = None
    calibrated_deltas: Optional[Tuple[float, ...]] = None
    # Feature composition toggles
    use_online_calibration: bool = True
    use_entropy_gating: bool = True
    use_clique_cache: bool = True
    use_adaptive_burst: bool = True
    use_tree_pruning: bool = True
    use_sam_drafter: bool = True
    batch_union: bool = True
    empty_slot_exact_warmup: bool = True
    # Router numerical parameters
    route_scale: float = 1.0
    norm_topk_prob: bool = True
    rank0_shallow_scale: float = 0.55
    rank0_mid_scale: float = 0.75
    rank0_deep_scale: float = 1.0
    # Speculative tree & burst parameters
    tree_max_nodes: int = 16
    tree_anchor_scale: float = 0.85
    tree_depth_slope: float = 0.12
    tree_max_depth_scale: float = 2.25
    tree_confidence_beta: float = 0.35
    tree_lambda_io: Optional[float] = None
    sam_min_match_len: int = 3
    rebalance_interval: int = 4
    # Sub-component configs (optional overrides)
    hw_profile: Optional[MoEHardwareProfile] = None
    gate_cfg: Optional[EntropyGateConfig] = None
    sensitivity_cfg: Optional[ZeroShotSensitivityConfig] = None
    online_cfg: Optional[OnlineLuckyRouteConfig] = None
    clique_cfg: Optional[CoActivationCliqueConfig] = None
    burst_cfg: Optional[BurstControllerConfig] = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.router_space not in ("score", "softmax"):
            raise ValueError(f"Unsupported router_space {self.router_space!r}")
        if self.n_layers <= 0 or self.n_experts <= 0 or self.topk <= 0:
            raise ValueError("n_layers, n_experts, and topk must be positive")
        if self.topk > self.n_experts:
            raise ValueError(f"topk={self.topk} cannot exceed n_experts={self.n_experts}")
        if self.tree_max_nodes < 1 or self.tree_max_nodes > 16:
            raise ValueError(f"tree_max_nodes must be in [1, 16], got {self.tree_max_nodes}")
        if self.total_slots < self.n_layers * self.cap_lo or self.total_slots > self.n_layers * self.cap_hi:
            raise ValueError(
                f"Infeasible total_slots={self.total_slots} for n_layers={self.n_layers}, "
                f"bounds=[{self.cap_lo}, {self.cap_hi}]"
            )

    @classmethod
    def from_hardware_profile(
        cls,
        profile: str | MoEHardwareProfile,
        mode: str = "burst_co_design",
        enabled: bool = True,
        resident_fraction: Optional[float] = None,
        calibrated_capacities: Optional[Sequence[int]] = None,
        calibrated_deltas: Optional[Sequence[float]] = None,
        use_online_calibration: Optional[bool] = None,
        target_miss_rate: Optional[float] = None,
        lam_miss_init: float = 0.15,
        rebalance_interval: int = 4,
    ) -> "UnifiedEngineConfig":
        """Build a canonical engine configuration from a named MoE hardware profile."""
        hw = MODEL_PROFILES[profile] if isinstance(profile, str) else profile
        rf = hw.resident_fraction if resident_fraction is None else float(resident_fraction)
        total_slots = int(round(hw.n_layers * hw.n_experts * rf))
        cap_lo = max(hw.topk * 2, int(round(hw.n_experts * max(0.15, rf * 0.55))))
        cap_hi = min(hw.n_experts, max(cap_lo + 1, int(round(hw.n_experts * min(1.0, rf * 1.65)))))
        total_slots = int(np.clip(total_slots, hw.n_layers * cap_lo, hw.n_layers * cap_hi))

        router_space = "softmax" if hw.penalty_space == "logit" else "score"
        online_flag = (mode != "calibrated") if use_online_calibration is None else bool(use_online_calibration)

        online_cfg = OnlineLuckyRouteConfig(
            n_layers=hw.n_layers,
            n_experts=hw.n_experts,
            topk=hw.topk,
            total_slots=total_slots,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            router_space=router_space,
            lam_miss_init=lam_miss_init,
            target_miss_rate=target_miss_rate,
            rebalance_interval=rebalance_interval,
        )

        return cls(
            n_layers=hw.n_layers,
            n_experts=hw.n_experts,
            topk=hw.topk,
            total_slots=total_slots,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            mode=mode,
            enabled=enabled,
            router_space=router_space,
            model_name=hw.name,
            calibrated_capacities=None if calibrated_capacities is None else tuple(int(c) for c in calibrated_capacities),
            calibrated_deltas=None if calibrated_deltas is None else tuple(float(d) for d in calibrated_deltas),
            use_online_calibration=online_flag,
            rebalance_interval=rebalance_interval,
            hw_profile=hw,
            online_cfg=online_cfg,
        )

    @classmethod
    def from_calibrated_profile(
        cls,
        profile_path: Path | str,
        profile_name: str,
        mode: str = "calibrated",
        enabled: bool = True,
        hw_profile: Optional[MoEHardwareProfile] = None,
    ) -> "UnifiedEngineConfig":
        """Load a calibrated profile JSON into a ``UnifiedEngineConfig`` (CPU-only)."""
        path = Path(profile_path)
        data = json.loads(path.read_text())
        prof = data["profiles"][profile_name]

        deltas_raw = prof.get("deltas")
        caps_raw = prof.get("caps") if prof.get("caps") is not None else prof.get("caps_050")
        n_layers = int(
            data.get("n_layers")
            or (len(deltas_raw) if deltas_raw else (len(caps_raw) if caps_raw else 40))
        )
        model_type = str(data.get("model_type") or "deepseek_v41")
        n_experts = int(data.get("n_experts", 384 if model_type == "deepseek_v41" else 256))
        topk = int(data.get("topk", 6 if model_type == "deepseek_v41" else 8))
        penalty_space = str(data.get("penalty_space", "score"))
        router_space = "softmax" if penalty_space == "logit" else "score"

        if caps_raw is not None:
            caps_tuple = tuple(int(c) for c in caps_raw)
            total_slots = int(sum(caps_tuple))
            cap_lo = min(caps_tuple)
            cap_hi = max(max(caps_tuple), min(n_experts, cap_lo + 1))
        else:
            rf = float(prof.get("caps_resident_fraction", data.get("resident_fraction", 0.50)))
            per_l = int(round(n_experts * rf))
            caps_tuple = tuple(per_l for _ in range(n_layers))
            total_slots = per_l * n_layers
            cap_lo = max(topk * 2, int(round(n_experts * max(0.15, rf * 0.55))))
            cap_hi = min(n_experts, max(cap_lo + 1, int(round(n_experts * min(1.0, rf * 1.65)))))

        deltas_tuple = (
            tuple(float(d) for d in deltas_raw)
            if deltas_raw is not None
            else tuple(0.0 for _ in range(n_layers))
        )
        return cls(
            n_layers=n_layers,
            n_experts=n_experts,
            topk=topk,
            total_slots=total_slots,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            mode=mode,
            enabled=enabled,
            router_space=router_space,
            model_name=str(data.get("model_name") or data.get("model") or model_type),
            calibrated_capacities=caps_tuple,
            calibrated_deltas=deltas_tuple,
            use_online_calibration=(mode != "calibrated"),
            hw_profile=hw_profile,
        )


@dataclass(frozen=True)
class DraftProposal:
    """Draft verification plan emitted by ``propose_draft_tree``."""

    draft_len: int
    verify_nodes: int
    proposal_mode: str  # exact_identity | linear_mtp | burst | balanced | contracted | sam_burst | pruned_tree
    token_ids: np.ndarray  # [NB] int32
    parent_indices: np.ndarray  # [NB] int32 (-1 for root)
    depths: np.ndarray  # [NB] int32 (depths[0] == 0)
    path_probs: np.ndarray  # [NB] float32
    tree_attention_mask: np.ndarray  # [NB, NB] bool
    expected_accepted: float
    sam_match: Optional[SAMDraftMatch] = None
    burst_decision: Optional[BurstDecision] = None
    pruned_tree: Optional[PrunedTreePlan] = None


@dataclass
class VerifyBatchRoutingResult:
    """Layer-wise routing decisions and cache telemetry emitted by ``route_verify_batch``."""

    layer_indices: List[np.ndarray]  # len == n_layers, each [NB, topk] uint32
    layer_weights: List[np.ndarray]  # len == n_layers, each [NB, topk] float32
    cold_union_per_layer: List[int]
    refs_per_layer: List[int]
    total_cold_union: int
    total_refs: int
    hit_rate: float
    prefetched_by_layer: List[List[int]]
    exact_identity: bool
    warmup_exact_layers: int


@dataclass(frozen=True)
class CommitSpineResult:
    """Post-verification commit summary emitted by ``commit_accepted_spine``."""

    accepted_tokens: Tuple[int, ...]
    accepted_count: int
    observed_accept_rate: float
    rebalanced: bool
    slots_moved: int
    evictions_on_resize: int
    step_count: int


@dataclass(frozen=True)
class UnifiedTelemetrySnapshot:
    """Serializable runtime telemetry snapshot."""

    model_name: str
    mode: str
    enabled: bool
    step_count: int
    total_slots: int
    allocated_slots: int
    capacities: Tuple[int, ...]
    deltas: Tuple[float, ...]
    mean_hit_rate: float
    ema_hit_rate: float
    ema_accept_rate: float
    current_draft_len: int
    sam_triggers: int
    total_slots_moved: int
    total_prefetches_issued: int
    prefetch_immediate_precision: float
    prefetch_window_precision: float
    clique_switch_events: int
    clique_memory_bytes: int
    regret_certificate: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Unified Tree + Entropy-Gated 2-Stage Batch-Union Routing Reference (CPU)
# ---------------------------------------------------------------------------


def _greedy_topk_row(
    base_row: np.ndarray,
    pen_row: np.ndarray,
    rank_scale: np.ndarray,
    topk: int,
) -> np.ndarray:
    """Exact rank-weighted sequential top-k selection with lowest-index tie-breaking."""
    ne = base_row.shape[0]
    taken = np.zeros(ne, dtype=bool)
    chosen = np.empty(topk, dtype=np.uint32)
    for k in range(topk):
        val = np.where(taken, np.float32(-np.inf), base_row - np.float32(rank_scale[k]) * pen_row)
        bi = int(np.argmax(val))
        chosen[k] = np.uint32(bi)
        taken[bi] = True
    return chosen


def route_exact_identity_scores_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    topk: int,
    route_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict 0.0-ULP unperturbed top-k score+bias router (zero penalty)."""
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    nb, ne = sc.shape
    base_v = (sc + np.asarray(bias, dtype=np.float32)[None, :]).astype(np.float32)
    zero_pen = np.zeros(ne, dtype=np.float32)
    ones_rank = np.ones(topk, dtype=np.float32)

    out_idx = np.empty((nb, topk), dtype=np.uint32)
    out_w = np.empty((nb, topk), dtype=np.float32)
    rscale = np.float32(route_scale)
    eps = np.float32(1e-20)
    for b in range(nb):
        chosen = _greedy_topk_row(base_v[b], zero_pen, ones_rank, topk)
        out_idx[b] = chosen
        wsum = np.float32(0.0)
        for j in range(topk):
            wsum = np.float32(wsum + sc[b, int(chosen[j])])
        inv = np.float32(rscale / np.float32(wsum + eps))
        for j in range(topk):
            out_w[b, j] = np.float32(sc[b, int(chosen[j])] * inv)
    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)


def route_exact_identity_softmax_numpy(
    logits: np.ndarray,
    topk: int,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict 0.0-ULP unperturbed top-k logit-space softmax router (zero penalty)."""
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]
    nb, ne = lg.shape
    max_l = np.max(lg, axis=-1, keepdims=True)
    ex = np.exp(np.maximum(lg - max_l, np.float32(-80.0))).astype(np.float32)
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

    zero_pen = np.zeros(ne, dtype=np.float32)
    ones_rank = np.ones(topk, dtype=np.float32)
    out_idx = np.empty((nb, topk), dtype=np.uint32)
    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    for b in range(nb):
        chosen = _greedy_topk_row(lg[b], zero_pen, ones_rank, topk)
        out_idx[b] = chosen
        if norm_topk_prob:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(chosen[j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(probs[b, int(chosen[j])] * inv)
    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)


def route_unified_tree_entropy_batch_union_numpy(
    scores_or_logits: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    *,
    router_space: str = "score",
    bias: Optional[np.ndarray] = None,
    node_depth: Optional[np.ndarray] = None,
    depth_scale: Optional[np.ndarray] = None,
    branch_weight: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    gate_cfg: Optional[EntropyGateConfig] = None,
    use_entropy_gating: bool = True,
    route_scale: float = 1.0,
    norm_topk_prob: bool = True,
    batch_union: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified CPU routing combining Tree-Depth/Branch Scaling, Entropy Gating, and 2-Stage Batch-Union.

    Preserves all three formal invariants:
      1. Exact 0.0-ULP parity when ``cold_pen <= 0`` everywhere or all experts are resident.
      2. Exact Stage-2 Batch-Union Free-Ride Monotonicity: because the per-node entropy
         and concentration gates depend strictly on unperturbed router outputs, Stage 2
         zeroes penalties strictly on ``R_L U P_1`` while holding all other penalties
         unchanged, guaranteeing ``U_2 \\ R_L subseteq U_1 \\ R_L`` (zero extra SSD reads).
      3. Exact unperturbed weight normalization matching ``route_exact_identity_*_numpy``.
    """
    arr = np.asarray(scores_or_logits, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    nb, ne = arr.shape

    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)

    # Fast exact-identity exit: zero penalty or all resident -> bit-exact unperturbed route
    if not np.any((~in_ram) & (cp > np.float32(0.0))):
        if router_space == "softmax":
            idx, w = route_exact_identity_softmax_numpy(arr, topk=topk, norm_topk_prob=norm_topk_prob)
        else:
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            idx, w = route_exact_identity_scores_numpy(arr, b_vec, topk=topk, route_scale=route_scale)
        return (idx[0], w[0]) if squeeze else (idx, w)

    nd = np.arange(nb, dtype=np.uint32) if node_depth is None else np.asarray(node_depth, dtype=np.uint32)
    ds = (
        make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1))
        if depth_scale is None
        else np.asarray(depth_scale, dtype=np.float32)
    )
    bw = np.ones(nb, dtype=np.float32) if branch_weight is None else np.asarray(branch_weight, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    clamped_d = np.minimum(nd, np.uint32(len(ds) - 1))
    node_scale = (ds[clamped_d] * bw).astype(np.float32)  # [nb]

    if router_space == "softmax":
        base_mat = arr
        max_l = np.max(arr, axis=-1, keepdims=True)
        ex = np.exp(np.maximum(arr - max_l, np.float32(-80.0))).astype(np.float32)
        weight_src = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        if use_entropy_gating:
            gate, _, _, _ = compute_softmax_entropy_gate(arr, cfg=gate_cfg or EntropyGateConfig.for_softmax_router())
        else:
            gate = np.ones((nb, ne), dtype=np.float32)
    else:
        b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        base_mat = (arr + b_vec[None, :]).astype(np.float32)
        weight_src = arr
        if use_entropy_gating:
            gate, _, _ = compute_entropy_concentration_gate(arr, b_vec, cfg=gate_cfg or EntropyGateConfig())
        else:
            gate = np.ones((nb, ne), dtype=np.float32)

    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1 = np.where(
        cold_mask[None, :],
        cp[None, :] * node_scale[:, None] * gate,
        np.float32(0.0),
    ).astype(np.float32)

    stage1_idx = np.empty((nb, topk), dtype=np.uint32)
    picked = np.zeros(ne, dtype=bool)
    has_cold = False
    for b in range(nb):
        chosen = _greedy_topk_row(base_mat[b], pen1[b], rs, topk)
        stage1_idx[b] = chosen
        picked[chosen] = True
        if np.any(~in_ram[chosen]):
            has_cold = True

    if batch_union and nb > 1 and has_cold:
        free_mask = in_ram | picked
        pen2 = np.where(free_mask[None, :], np.float32(0.0), pen1).astype(np.float32)
        out_idx = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            out_idx[b] = _greedy_topk_row(base_mat[b], pen2[b], rs, topk)
    else:
        out_idx = stage1_idx

    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    rscale = np.float32(route_scale if router_space == "score" else 1.0)
    do_norm = True if router_space == "score" else bool(norm_topk_prob)
    for b in range(nb):
        if do_norm:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + weight_src[b, int(out_idx[b, j])])
            inv = np.float32(rscale / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(weight_src[b, int(out_idx[b, j])] * inv)

    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)

from luckyroute._unified_init import _UnifiedEngineInitMixin
from luckyroute._unified_proposal import _UnifiedEngineProposalMixin
from luckyroute._unified_routing import _UnifiedEngineRoutingMixin

class UnifiedLuckyRouteEngine(_UnifiedEngineInitMixin, _UnifiedEngineProposalMixin, _UnifiedEngineRoutingMixin):
    """Unified LuckyRoute engine coordinating speculative tree proposal, gated routing, and cache state."""
