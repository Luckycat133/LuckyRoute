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


# ---------------------------------------------------------------------------
# Configuration & Lifecycle Data Structures
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# UnifiedLuckyRouteEngine
# ---------------------------------------------------------------------------


class UnifiedLuckyRouteEngine:
    """End-to-end unified LuckyRoute engine composing all runtime primitives.

    Lifecycle per decode step:
      1. ``propose_draft_tree(...)`` — selects adaptive burst width / pruned draft tree
      2. ``route_verify_batch(...)`` — executes layer-wise routing & clique cache prefetch
      3. ``commit_accepted_spine(...)`` — commits accepted tokens, updates online controller
      4. ``rebalance_capacities(...)`` — enforces exact slot conservation & cache resize
      5. ``telemetry_snapshot()`` — emits full diagnostic snapshot
    """

    def __init__(
        self,
        cfg: UnifiedEngineConfig,
        gate_weights: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.topk = int(cfg.topk)
        self.enabled = bool(cfg.enabled)

        # Hardware profile (synthesized cleanly if caller supplies custom dimensions)
        self.hw_profile: MoEHardwareProfile = cfg.hw_profile or MoEHardwareProfile(
            name=cfg.model_name,
            family="custom_moe",
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            topk=self.topk,
            resident_fraction=float(cfg.total_slots) / float(self.n_layers * self.n_experts),
            mb_per_expert=10.0,
            ssd_bandwidth_gb_s=5.30,
            gpu_base_ms=45.0,
            gpu_slope_ms_per_tok=1.50,
            draft_ms_per_tok=0.55,
            penalty_space="logit" if cfg.router_space == "softmax" else "score",
            native_mtp_depth=4,
        )

        # Resolve per-layer gate config
        self.gate_cfg: EntropyGateConfig = cfg.gate_cfg or (
            EntropyGateConfig.for_softmax_router()
            if cfg.router_space == "softmax"
            else EntropyGateConfig()
        )

        # Determine active sub-modules by declarative mode
        self._online_active: bool = (
            cfg.mode == "zero_shot_online"
            or (cfg.mode == "burst_co_design" and cfg.use_online_calibration)
        )
        self._clique_active: bool = (
            cfg.mode in ("zero_shot_online", "burst_co_design") and cfg.use_clique_cache
        )
        self._burst_active: bool = cfg.mode == "burst_co_design" and cfg.use_adaptive_burst

        # 1. Sensitivity Proxy + Online Self-Calibrating Controller (or Calibrated State)
        self.online_controller: Optional[OnlineSelfCalibratingLuckyRoute] = None
        if self._online_active:
            online_cfg = cfg.online_cfg or OnlineLuckyRouteConfig(
                n_layers=self.n_layers,
                n_experts=self.n_experts,
                topk=self.topk,
                total_slots=cfg.total_slots,
                cap_lo=cfg.cap_lo,
                cap_hi=cfg.cap_hi,
                router_space=cfg.router_space,
                rebalance_interval=cfg.rebalance_interval,
                batch_union=cfg.batch_union,
                rank0_shallow_scale=cfg.rank0_shallow_scale,
                rank0_mid_scale=cfg.rank0_mid_scale,
                rank0_deep_scale=cfg.rank0_deep_scale,
                gate_cfg=self.gate_cfg,
                sensitivity_cfg=cfg.sensitivity_cfg,
            )
            self.online_controller = OnlineSelfCalibratingLuckyRoute(
                cfg=online_cfg,
                decoder_block_indices=cfg.decoder_block_indices,
                n_decoder_blocks=cfg.n_decoder_blocks,
                gate_weights=gate_weights,
            )
            self.sensitivity_proxy = self.online_controller.sensitivity_proxy
            self._capacities = self.online_controller.caps.copy()
            self._deltas = self.online_controller.deltas.copy()
        else:
            self.sensitivity_proxy = ZeroShotSensitivityProxy(
                n_layers=self.n_layers,
                decoder_block_indices=cfg.decoder_block_indices,
                n_decoder_blocks=cfg.n_decoder_blocks,
                gate_weights=gate_weights,
                cfg=cfg.sensitivity_cfg,
            )
            if cfg.calibrated_capacities is not None:
                raw_caps = np.asarray(cfg.calibrated_capacities, dtype=np.float64)
                if raw_caps.shape != (self.n_layers,):
                    raise ValueError(
                        f"calibrated_capacities length {raw_caps.size} != n_layers {self.n_layers}"
                    )
                c_proj = project_box_simplex_kl(raw_caps, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
                self._capacities = hamilton_round_capacities(c_proj, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
            else:
                init_c = np.full(self.n_layers, float(cfg.total_slots) / float(self.n_layers), dtype=np.float64)
                self._capacities = hamilton_round_capacities(init_c, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)

            if cfg.calibrated_deltas is not None:
                d_arr = np.asarray(cfg.calibrated_deltas, dtype=np.float64)
                if d_arr.shape != (self.n_layers,):
                    raise ValueError(
                        f"calibrated_deltas length {d_arr.size} != n_layers {self.n_layers}"
                    )
                self._deltas = np.maximum(d_arr, 0.0)
            else:
                self._deltas = np.zeros(self.n_layers, dtype=np.float64)

        # 2. Per-layer Entropy-Gated Routers & Rank-0 Depth Protection
        self._entropy_routers: List[EntropyGatedLuckyRoute] = []
        self._rank_scales: List[np.ndarray] = []
        for l in range(self.n_layers):  # noqa: E741
            u_l = float(self.sensitivity_proxy.depth_frac[l])
            if u_l < 0.40:
                r0 = cfg.rank0_shallow_scale
            elif u_l < 0.65:
                r0 = cfg.rank0_mid_scale
            else:
                r0 = cfg.rank0_deep_scale
            rs = np.array([r0] + [1.0] * (self.topk - 1), dtype=np.float32)
            self._rank_scales.append(rs)
            self._entropy_routers.append(
                EntropyGatedLuckyRoute(
                    gate_cfg=self.gate_cfg,
                    batch_union=cfg.batch_union,
                    rank_scales=(r0,),
                )
            )

        # 3. Cross-Layer Co-Activation Clique Cache
        clique_cfg = cfg.clique_cfg or CoActivationCliqueConfig(
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            topk=self.topk,
            prefetch_k=2 if self._clique_active else 0,
        )
        self.clique_cache = CoActivationCliqueCache(
            cfg=clique_cfg,
            capacities=self._capacities.tolist(),
        )

        # 4. Burst & Tree Speculative Co-Design Primitives
        self.sam_drafter = SuffixAutomatonDrafter(min_match_len=cfg.sam_min_match_len)
        burst_cfg = cfg.burst_cfg or BurstControllerConfig(
            d_min=1,
            d_max=min(15, cfg.tree_max_nodes - 1) if cfg.tree_max_nodes > 1 else 1,
        )
        self.burst_controller = AdaptiveBurstController(
            hw=self.hw_profile,
            cfg=burst_cfg,
            initial_hit_rate=0.96,
            initial_alpha=0.76,
        )
        if cfg.tree_lambda_io is not None:
            self.tree_pruner = CacheGuidedTreePruner(
                lambda_io=cfg.tree_lambda_io,
                mb_per_expert=self.hw_profile.mb_per_expert,
                max_nodes=cfg.tree_max_nodes,
            )
        else:
            self.tree_pruner = CacheGuidedTreePruner.calibrated_for_hardware(
                hw=self.hw_profile,
                max_nodes=cfg.tree_max_nodes,
            )
        self.tree_router = TreeBatchUnionRouter(
            anchor_scale=cfg.tree_anchor_scale,
            depth_slope=cfg.tree_depth_slope,
            max_depth_scale=cfg.tree_max_depth_scale,
            confidence_beta=cfg.tree_confidence_beta,
            batch_union=cfg.batch_union,
        )

        # Runtime state & counters
        self.step_count: int = 0
        self._sam_triggers: int = 0
        self._total_slots_moved: int = 0
        self._cum_hits: int = 0
        self._cum_refs: int = 0
        self._last_hit_rate: float = 1.0
        self._last_proposal: Optional[DraftProposal] = None
        self._last_scores_or_logits: Optional[List[np.ndarray]] = None
        self._last_biases: Optional[List[Optional[np.ndarray]]] = None
        self._last_slot_tables: Optional[List[np.ndarray]] = None

    # -----------------------------------------------------------------------
    # Properties & Controls
    # -----------------------------------------------------------------------

    @property
    def capacities(self) -> np.ndarray:
        """Current integer per-layer resident capacities (exact sum == total_slots)."""
        return self._capacities.copy()

    @property
    def deltas(self) -> np.ndarray:
        """Current per-layer base cold penalties."""
        if not self.enabled:
            return np.zeros(self.n_layers, dtype=np.float64)
        return self._deltas.copy()

    def set_enabled(self, enabled: bool) -> None:
        """Toggle LuckyRoute ON/OFF dynamically (OFF guarantees 0.0-ULP identity)."""
        self.enabled = bool(enabled)

    def get_cold_penalty_vector(self, layer_idx: int, slot_table: Optional[np.ndarray] = None) -> np.ndarray:
        """Return per-expert base cold penalty vector ``[E] float32`` for ``layer_idx``."""
        if not self.enabled:
            return np.zeros(self.n_experts, dtype=np.float32)
        l = int(layer_idx)  # noqa: E741
        # Empty-Slot Exact Warmup Guard: while cache has unoccupied slots, enforce 0.0 penalty
        if self.cfg.empty_slot_exact_warmup:
            if slot_table is not None:
                st = np.asarray(slot_table)
                n_res = int(np.sum(st)) if st.dtype == np.bool_ else int(np.sum(st >= 0))
            else:
                n_res = int(self.clique_cache.res_count[l])
            if n_res < int(self._capacities[l]):
                return np.zeros(self.n_experts, dtype=np.float32)
        d = float(self._deltas[l])
        return np.full(self.n_experts, np.float32(max(d, 0.0)), dtype=np.float32)

    def warm_cache_from_counts(self, expert_counts: Sequence[np.ndarray]) -> None:
        """Pre-populate resident cache slots from initial expert counts (optional warmup)."""
        if len(expert_counts) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(expert_counts)}")
        for l in range(self.n_layers):  # noqa: E741
            cnt = np.asarray(expert_counts[l], dtype=np.float64).ravel()
            cap = int(self._capacities[l])
            self.clique_cache.resident[l, :] = False
            self.clique_cache.res_count[l] = 0
            if cap > 0:
                order = np.argsort(-cnt, kind="mergesort")[:cap]
                self.clique_cache.resident[l, order] = True
                self.clique_cache.res_count[l] = int(order.size)
                self.clique_cache.crf[l, order] = np.maximum(cnt[order].astype(np.float32), np.float32(1.0))
                self.clique_cache.last_used[l, order] = 0
            if self.online_controller is not None:
                self.online_controller.online_counts[l] = cnt.copy()

    def ingest_context(self, tokens: Sequence[int]) -> None:
        """Index prompt or repository tokens into the Suffix Automaton drafter."""
        if tokens:
            self.sam_drafter.ingest(tokens)

    # -----------------------------------------------------------------------
    # Lifecycle Step 1: Propose Draft Tree / Adaptive Burst Width
    # -----------------------------------------------------------------------

    @staticmethod
    def _build_linear_proposal(
        draft_tokens: Sequence[int],
        step_alphas: Sequence[float],
        root_token: int,
        proposal_mode: str,
        sam_match: Optional[SAMDraftMatch] = None,
        burst_decision: Optional[BurstDecision] = None,
    ) -> DraftProposal:
        d = len(draft_tokens)
        nb = 1 + d
        token_ids = np.array([int(root_token)] + [int(t) for t in draft_tokens], dtype=np.int32)
        parent_indices = np.array([-1] + list(range(d)), dtype=np.int32)
        depths = np.arange(nb, dtype=np.int32)
        probs = np.ones(nb, dtype=np.float32)
        prod = 1.0
        for i in range(d):
            a_i = float(step_alphas[i]) if i < len(step_alphas) else 0.70
            prod *= float(np.clip(a_i, 0.0, 1.0))
            probs[i + 1] = np.float32(prod)
        mask = np.tril(np.ones((nb, nb), dtype=bool))
        return DraftProposal(
            draft_len=d,
            verify_nodes=nb,
            proposal_mode=proposal_mode,
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            path_probs=probs,
            tree_attention_mask=mask,
            expected_accepted=float(np.sum(probs)),
            sam_match=sam_match,
            burst_decision=burst_decision,
            pruned_tree=None,
        )

    def propose_draft_tree(
        self,
        context_tail: Sequence[int],
        mtp_step_alphas: Optional[Sequence[float]] = None,
        mtp_draft_tokens: Optional[Sequence[int]] = None,
        candidate_nodes: Optional[Sequence[DraftTreeNode]] = None,
        head2_pred_scores: Optional[np.ndarray] = None,
        hit_rate_override: Optional[float] = None,
        apply_hysteresis: bool = True,
    ) -> DraftProposal:
        """Select optimal draft width or cache-pruned verification tree for the next step.

        Args:
            context_tail: Recent token IDs ending at the current anchor token.
            mtp_step_alphas: Per-step draft acceptance probabilities from MTP/EAGLE head.
            mtp_draft_tokens: Candidate draft token IDs from MTP/EAGLE head.
            candidate_nodes: Optional explicit draft tree candidates for ``CacheGuidedTreePruner``.
            head2_pred_scores: Optional ``[N_cand, L, E]`` Head-2 predicted scores used to
                populate ``predicted_cold_experts`` on ``candidate_nodes`` if empty.
            hit_rate_override: Optional override for current cache hit rate telemetry.
            apply_hysteresis: Whether to apply anti-chatter hysteresis in ``AdaptiveBurstController``.
        """
        root_tok = int(context_tail[-1]) if context_tail else 0
        native_d = int(np.clip(self.hw_profile.native_mtp_depth, 1, max(1, self.cfg.tree_max_nodes - 1)))

        if not self.enabled:
            d = min(native_d, len(mtp_draft_tokens)) if mtp_draft_tokens is not None else native_d
            toks = (
                list(mtp_draft_tokens[:d])
                if mtp_draft_tokens is not None
                else [root_tok + i + 1 for i in range(d)]
            )
            alphas = (
                list(mtp_step_alphas[:d])
                if mtp_step_alphas is not None
                else [0.75] * d
            )
            prop = self._build_linear_proposal(toks, alphas, root_tok, proposal_mode="exact_identity")
            self._last_proposal = prop
            return prop

        if not self._burst_active:
            d = min(native_d, len(mtp_draft_tokens)) if mtp_draft_tokens is not None else native_d
            toks = (
                list(mtp_draft_tokens[:d])
                if mtp_draft_tokens is not None
                else [root_tok + i + 1 for i in range(d)]
            )
            alphas = (
                list(mtp_step_alphas[:d])
                if mtp_step_alphas is not None
                else [self.burst_controller.ema_alpha] * d
            )
            prop = self._build_linear_proposal(toks, alphas, root_tok, proposal_mode="linear_mtp")
            self._last_proposal = prop
            return prop

        # Burst Co-Design Mode:
        # 1. Query O(1) Suffix Automaton for zero-compute verbatim burst matches
        sam_match: Optional[SAMDraftMatch] = None
        if self.cfg.use_sam_drafter and context_tail:
            sam_match = self.sam_drafter.match_suffix(
                context_tail=context_tail,
                max_draft=self.burst_controller.cfg.d_max,
                exclude_tail_len=1,
            )
            if sam_match.match_len > 0 and len(sam_match.tokens) > 0:
                self._sam_triggers += 1
            else:
                sam_match = None

        # 2. Closed-form Adaptive Burst Controller selects optimal draft length d
        hr = self.burst_controller.ema_hit_rate if hit_rate_override is None else float(hit_rate_override)
        decision = self.burst_controller.select_draft_length(
            step_alphas=mtp_step_alphas,
            hit_rate=hr,
            sam_match=sam_match,
            apply_hysteresis=apply_hysteresis and (self.step_count > 0),
        )
        node_budget = int(np.clip(decision.verify_nodes, 1, self.cfg.tree_max_nodes))

        # 3. Cache-Guided Tree Pruning (when candidate tree is supplied or SAM has multi-occurrence branches)
        nodes_to_prune: Optional[List[DraftTreeNode]] = None
        if self.cfg.use_tree_pruning and candidate_nodes is not None and len(candidate_nodes) > 0:
            nodes_to_prune = list(candidate_nodes)
            if head2_pred_scores is not None:
                slot_mat = np.stack([self.clique_cache.get_slot_table(l) for l in range(self.n_layers)], axis=0)  # noqa: E741
                cold_pen_mat = np.stack(
                    [self.get_cold_penalty_vector(l, slot_mat[l]) for l in range(self.n_layers)], axis=0  # noqa: E741
                )
                cold_lists = predict_node_cold_experts_from_head2(
                    pred_scores=head2_pred_scores,
                    slot_table=slot_mat,
                    topk=self.topk,
                    cold_pen=cold_pen_mat,
                )
                enriched: List[DraftTreeNode] = []
                for idx, node in enumerate(nodes_to_prune):
                    if not node.predicted_cold_experts and idx < len(cold_lists):
                        enriched.append(
                            DraftTreeNode(
                                node_id=node.node_id,
                                parent_id=node.parent_id,
                                depth=node.depth,
                                token_id=node.token_id,
                                step_log_prob=node.step_log_prob,
                                cum_log_prob=node.cum_log_prob,
                                predicted_cold_experts=cold_lists[idx],
                            )
                        )
                    else:
                        enriched.append(node)
                nodes_to_prune = enriched
        elif (
            self.cfg.use_tree_pruning
            and sam_match is not None
            and len(sam_match.candidate_branches) > 1
            and node_budget >= 3
        ):
            # Construct multi-branch candidate tree from SAM's distinct historical continuations
            nodes_to_prune = [
                DraftTreeNode(
                    node_id=0,
                    parent_id=-1,
                    depth=0,
                    token_id=root_tok,
                    step_log_prob=0.0,
                    cum_log_prob=0.0,
                )
            ]
            next_id = 1
            for b_idx, branch in enumerate(sam_match.candidate_branches[:3]):
                parent = 0
                cum_lp = 0.0
                branch_prior = 1.0 if b_idx == 0 else (0.55 if b_idx == 1 else 0.35)
                for step_i, tok in enumerate(branch[: decision.draft_len]):
                    a_step = (
                        sam_match.step_alphas[step_i]
                        if step_i < len(sam_match.step_alphas)
                        else 0.70
                    ) * (branch_prior if step_i == 0 else 1.0)
                    lp = math.log(max(min(a_step, 0.995), 1e-4))
                    cum_lp += lp
                    nodes_to_prune.append(
                        DraftTreeNode(
                            node_id=next_id,
                            parent_id=parent,
                            depth=step_i + 1,
                            token_id=int(tok),
                            step_log_prob=lp,
                            cum_log_prob=cum_lp,
                        )
                    )
                    parent = next_id
                    next_id += 1

        if nodes_to_prune is not None:
            plan = self.tree_pruner.prune(nodes_to_prune, max_nodes=node_budget)
            prop = DraftProposal(
                draft_len=max(0, int(len(plan.selected_node_ids)) - 1),
                verify_nodes=int(len(plan.selected_node_ids)),
                proposal_mode="pruned_tree",
                token_ids=plan.token_ids,
                parent_indices=plan.parent_indices,
                depths=plan.depths,
                path_probs=plan.path_probs,
                tree_attention_mask=plan.tree_attention_mask,
                expected_accepted=plan.expected_accepted_tokens,
                sam_match=sam_match,
                burst_decision=decision,
                pruned_tree=plan,
            )
            self._last_proposal = prop
            return prop

        # Linear adaptive burst proposal (combining SAM prefix + MTP tail)
        d = decision.draft_len
        draft_toks: List[int] = []
        draft_alphas: List[float] = []
        sam_len = len(sam_match.tokens) if sam_match is not None else 0
        for i in range(d):
            if i < sam_len and sam_match is not None:
                draft_toks.append(int(sam_match.tokens[i]))
                draft_alphas.append(float(sam_match.step_alphas[i]))
            elif mtp_draft_tokens is not None and i < len(mtp_draft_tokens):
                draft_toks.append(int(mtp_draft_tokens[i]))
                a_i = (
                    float(mtp_step_alphas[i])
                    if (mtp_step_alphas is not None and i < len(mtp_step_alphas))
                    else self.burst_controller.ema_alpha
                )
                draft_alphas.append(a_i)
            else:
                draft_toks.append(root_tok + i + 1)
                a_i = (
                    float(mtp_step_alphas[i])
                    if (mtp_step_alphas is not None and i < len(mtp_step_alphas))
                    else float(self.burst_controller.ema_alpha * (0.98 ** i))
                )
                draft_alphas.append(a_i)

        prop = self._build_linear_proposal(
            draft_toks,
            draft_alphas,
            root_tok,
            proposal_mode=decision.mode,
            sam_match=sam_match,
            burst_decision=decision,
        )
        self._last_proposal = prop
        return prop

    # -----------------------------------------------------------------------
    # Lifecycle Step 2: Route Verify Batch (All Layers) + Clique Cache Prefetch
    # -----------------------------------------------------------------------

    def route_single_layer(
        self,
        layer_idx: int,
        scores_or_logits: np.ndarray,
        slot_table: Optional[np.ndarray] = None,
        bias: Optional[np.ndarray] = None,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        route_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route one layer's token/tree verify batch with strict invariants."""
        l = int(layer_idx)  # noqa: E741
        r_scale = self.cfg.route_scale if route_scale is None else float(route_scale)
        st = self.clique_cache.get_slot_table(l) if slot_table is None else np.asarray(slot_table)

        if not self.enabled:
            if self.cfg.router_space == "softmax":
                return route_exact_identity_softmax_numpy(
                    scores_or_logits, topk=self.topk, norm_topk_prob=self.cfg.norm_topk_prob
                )
            b_vec = (
                np.zeros(self.n_experts, dtype=np.float32)
                if bias is None
                else np.asarray(bias, dtype=np.float32)
            )
            return route_exact_identity_scores_numpy(
                scores_or_logits, b_vec, topk=self.topk, route_scale=r_scale
            )

        cold_pen = self.get_cold_penalty_vector(l, slot_table=st)
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        nb = 1 if arr.ndim == 1 else int(arr.shape[0])

        # Tree-aware depth & branch confidence scales in burst_co_design mode
        if self.cfg.mode == "burst_co_design":
            nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
            ds = self.tree_router.depth_scale
            bw = (
                np.ones(nb, dtype=np.float32)
                if path_probs is None
                else make_branch_confidence_scale(path_probs, confidence_beta=self.cfg.tree_confidence_beta)
            )
        else:
            nd = np.arange(nb, dtype=np.uint32)
            ds = make_tree_depth_scale(
                max_depth=max(16, nb + 1),
                anchor_scale=0.85 if nb > 1 else 1.0,
                depth_slope=0.15 if nb > 1 else 0.0,
                max_scale=2.25,
            )
            bw = np.ones(nb, dtype=np.float32)

        return route_unified_tree_entropy_batch_union_numpy(
            scores_or_logits=arr,
            cold_pen=cold_pen,
            slot_table=st,
            topk=self.topk,
            router_space=self.cfg.router_space,
            bias=bias,
            node_depth=nd,
            depth_scale=ds,
            branch_weight=bw,
            rank_scale=self._rank_scales[l],
            gate_cfg=self.gate_cfg,
            use_entropy_gating=self.cfg.use_entropy_gating,
            route_scale=r_scale,
            norm_topk_prob=self.cfg.norm_topk_prob,
            batch_union=self.cfg.batch_union,
        )

    def route_verify_batch(
        self,
        layer_scores_or_logits: Sequence[np.ndarray],
        proposal: Optional[DraftProposal] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        slot_tables: Optional[Sequence[np.ndarray]] = None,
        zeroshot_gate_scores: Optional[Sequence[Optional[np.ndarray]]] = None,
        update_cache: bool = True,
    ) -> VerifyBatchRoutingResult:
        """Route a full verify batch across all ``n_layers`` and update cache/prefetch state."""
        if len(layer_scores_or_logits) != self.n_layers:
            raise ValueError(
                f"Expected {self.n_layers} layers of scores/logits, got {len(layer_scores_or_logits)}"
            )

        prop = proposal if proposal is not None else self._last_proposal
        depths = prop.depths if prop is not None else None
        path_probs = prop.path_probs if prop is not None else None

        layer_indices: List[np.ndarray] = []
        layer_weights: List[np.ndarray] = []
        cold_union_per_layer: List[int] = []
        refs_per_layer: List[int] = []
        used_slot_tables: List[np.ndarray] = []
        warmup_exact_layers = 0

        for l in range(self.n_layers):  # noqa: E741
            arr = np.asarray(layer_scores_or_logits[l], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            b_l = None if layer_biases is None else layer_biases[l]
            st_l = (
                self.clique_cache.get_slot_table(l)
                if slot_tables is None
                else np.asarray(slot_tables[l])
            )
            used_slot_tables.append(st_l)
            in_ram = st_l.astype(bool) if st_l.dtype == np.bool_ else (st_l >= 0)
            if self.enabled and self.cfg.empty_slot_exact_warmup and int(np.sum(in_ram)) < int(self._capacities[l]):
                warmup_exact_layers += 1

            idx_l, w_l = self.route_single_layer(
                layer_idx=l,
                scores_or_logits=arr,
                slot_table=st_l,
                bias=b_l,
                depths=depths,
                path_probs=path_probs,
            )
            layer_indices.append(idx_l)
            layer_weights.append(w_l)

            uniq = np.unique(idx_l.reshape(-1))
            n_refs = int(uniq.size)
            n_cold = int(np.sum(~in_ram[uniq]))
            refs_per_layer.append(n_refs)
            cold_union_per_layer.append(n_cold)

        prefetched_by_layer: List[List[int]] = [[] for _ in range(self.n_layers)]
        if update_cache and self.enabled:
            _, _, prefetched_by_layer = self.clique_cache.step_token(
                layer_experts=layer_indices,
                zeroshot_gate_scores=zeroshot_gate_scores,
            )

        total_cold = int(sum(cold_union_per_layer))
        total_refs = int(sum(refs_per_layer))
        hit_rate = 1.0 - (float(total_cold) / float(max(total_refs, 1)))
        self._last_hit_rate = hit_rate
        self._cum_hits += max(0, total_refs - total_cold)
        self._cum_refs += total_refs

        # Cache batch tensors for optional online controller update on commit
        self._last_scores_or_logits = [
            np.asarray(x, dtype=np.float32) for x in layer_scores_or_logits
        ]
        self._last_biases = (
            None
            if layer_biases is None
            else [None if b is None else np.asarray(b, dtype=np.float32) for b in layer_biases]
        )
        self._last_slot_tables = used_slot_tables

        return VerifyBatchRoutingResult(
            layer_indices=layer_indices,
            layer_weights=layer_weights,
            cold_union_per_layer=cold_union_per_layer,
            refs_per_layer=refs_per_layer,
            total_cold_union=total_cold,
            total_refs=total_refs,
            hit_rate=hit_rate,
            prefetched_by_layer=prefetched_by_layer,
            exact_identity=(not self.enabled),
            warmup_exact_layers=warmup_exact_layers,
        )

    # -----------------------------------------------------------------------
    # Lifecycle Step 3 & 4: Commit Accepted Spine & Rebalance Capacities
    # -----------------------------------------------------------------------

    def rebalance_capacities(self, force: bool = False) -> Tuple[np.ndarray, int, int]:
        """Synchronize integer capacities from online Primal-Dual controller to cache.

        Enforces exact slot conservation ``sum(C_L) == total_slots`` and box bounds
        ``cap_lo <= C_L <= cap_hi``. Returns ``(capacities, slots_moved, evictions)``.
        """
        if not self.enabled or self.online_controller is None:
            return self._capacities.copy(), 0, 0

        if force:
            cand = hamilton_round_capacities(
                self.online_controller.c_cont,
                self.cfg.total_slots,
                self.cfg.cap_lo,
                self.cfg.cap_hi,
            )
            self.online_controller.caps = cand
        else:
            cand = self.online_controller.caps.copy()

        diff = np.abs(cand - self._capacities)
        slots_moved = int(np.sum(diff) // 2)
        evictions = 0
        if slots_moved > 0 or force:
            self._capacities = cand
            self._total_slots_moved += slots_moved
            evictions = self.clique_cache.resize_capacities(self._capacities.tolist())

        assert int(np.sum(self._capacities)) == int(self.cfg.total_slots), (
            f"Slot conservation violated: {int(np.sum(self._capacities))} != {self.cfg.total_slots}"
        )
        return self._capacities.copy(), slots_moved, evictions

    def commit_accepted_spine(
        self,
        accepted_tokens: Sequence[int],
        proposed_draft_len: Optional[int] = None,
        layer_scores_or_logits: Optional[Sequence[np.ndarray]] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        layer_h_norms: Optional[Sequence[Optional[float]]] = None,
        auto_rebalance: bool = True,
    ) -> CommitSpineResult:
        """Commit verified accepted tokens, update SAM/Burst/Online controllers, and rebalance."""
        acc_tuple = tuple(int(t) for t in accepted_tokens)
        n_acc = len(acc_tuple)

        # Feed accepted tokens into Suffix Automaton (keeps SAM synced with generation)
        if self.cfg.use_sam_drafter and acc_tuple:
            self.sam_drafter.ingest(acc_tuple)

        d_prop = (
            int(proposed_draft_len)
            if proposed_draft_len is not None
            else (self._last_proposal.draft_len if self._last_proposal is not None else max(n_acc - 1, 1))
        )
        # Accepted draft tokens exclude the guaranteed anchor token
        draft_accepted = max(0, n_acc - 1)
        obs_alpha = float(np.clip(draft_accepted / float(max(d_prop, 1)), 0.05, 0.995))

        if self.enabled:
            self.burst_controller.observe(
                observed_hit_rate=self._last_hit_rate,
                observed_accept_rate=obs_alpha,
            )

        rebalanced = False
        slots_moved = 0
        evictions = 0

        if self.enabled and self.online_controller is not None:
            scores_src = (
                layer_scores_or_logits
                if layer_scores_or_logits is not None
                else self._last_scores_or_logits
            )
            biases_src = layer_biases if layer_biases is not None else self._last_biases
            if scores_src is not None:
                res_masks = [self.clique_cache.get_resident_mask(l) for l in range(self.n_layers)]  # noqa: E741
                self.online_controller.step_update(
                    layer_scores_or_logits=scores_src,
                    layer_biases=biases_src,
                    layer_resident_masks=res_masks,
                    layer_h_norms=layer_h_norms,
                    use_entropy_gate=self.cfg.use_entropy_gating,
                )
                self._deltas = self.online_controller.deltas.copy()
                if auto_rebalance:
                    _, slots_moved, evictions = self.rebalance_capacities(force=False)
                    rebalanced = slots_moved > 0

        self.step_count += 1
        return CommitSpineResult(
            accepted_tokens=acc_tuple,
            accepted_count=n_acc,
            observed_accept_rate=obs_alpha,
            rebalanced=rebalanced,
            slots_moved=slots_moved,
            evictions_on_resize=evictions,
            step_count=self.step_count,
        )

    # -----------------------------------------------------------------------
    # Lifecycle Step 5: Telemetry Snapshot
    # -----------------------------------------------------------------------

    def telemetry_snapshot(self) -> UnifiedTelemetrySnapshot:
        """Return a complete, JSON-serializable runtime telemetry snapshot."""
        mean_hr = float(self._cum_hits) / float(max(self._cum_refs, 1)) if self._cum_refs > 0 else 1.0
        regret = (
            self.online_controller.regret_bound_certificate()
            if self.online_controller is not None
            else None
        )
        return UnifiedTelemetrySnapshot(
            model_name=self.cfg.model_name,
            mode=self.cfg.mode,
            enabled=self.enabled,
            step_count=self.step_count,
            total_slots=int(self.cfg.total_slots),
            allocated_slots=int(np.sum(self._capacities)),
            capacities=tuple(int(c) for c in self._capacities),
            deltas=tuple(round(float(d), 6) for d in self.deltas),
            mean_hit_rate=mean_hr,
            ema_hit_rate=float(self.burst_controller.ema_hit_rate),
            ema_accept_rate=float(self.burst_controller.ema_alpha),
            current_draft_len=int(self.burst_controller.current_d),
            sam_triggers=self._sam_triggers,
            total_slots_moved=self._total_slots_moved,
            total_prefetches_issued=int(self.clique_cache.stats.prefetches_issued),
            prefetch_immediate_precision=float(self.clique_cache.stats.prefetch_immediate_precision),
            prefetch_window_precision=float(self.clique_cache.stats.prefetch_window_precision),
            clique_switch_events=int(self.clique_cache.stats.switch_events),
            clique_memory_bytes=int(self.clique_cache.tracker.memory_bytes),
            regret_certificate=regret,
        )


# ---------------------------------------------------------------------------
# Drop-in oMLX Runtime Adapter (CPU-safe, lazy MLX conversion only if passed)
# ---------------------------------------------------------------------------


def _to_numpy_f32(arr: Any) -> Tuple[np.ndarray, bool]:
    """Convert NumPy or duck-typed MLX array to float32 NumPy without importing MLX."""
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float32, copy=False), False
    return np.asarray(arr, dtype=np.float32), True


def _to_numpy_slot_table(slots_obj: Any) -> np.ndarray:
    """Extract live [E] slot table from oMLX `_slot_table_mx`, `cache.map`, or array."""
    if isinstance(slots_obj, np.ndarray):
        return slots_obj
    st = getattr(slots_obj, "_slot_table_mx", None)
    if st is None:
        st = getattr(slots_obj, "map", None)
    if st is None:
        st = slots_obj
    return np.asarray(st)


class OMLXUnifiedAdapter:
    """Drop-in adapter exposing ``UnifiedLuckyRouteEngine`` to an ``omlx`` runtime.

    Mirrors the routing interface of ``luckyroute.omlx_plugin.HotRouteRuntime``
    while adding speculative tree proposal, online Primal-Dual rebalancing, and
    cross-layer clique prefetch hooks. Safe on pure CPU (zero MLX import unless
    an MLX array is explicitly supplied at call time).
    """

    def __init__(
        self,
        engine: UnifiedLuckyRouteEngine,
        target_runtime: Optional[Any] = None,
        attr_name: str = "luckyroute_unified",
    ) -> None:
        self.engine = engine
        self._target_runtime = target_runtime
        self._attr_name = attr_name
        self._had_prev_attr = False
        self._prev_attr_val: Any = None
        if target_runtime is not None:
            self._had_prev_attr = hasattr(target_runtime, attr_name)
            if self._had_prev_attr:
                self._prev_attr_val = getattr(target_runtime, attr_name)
            setattr(target_runtime, attr_name, self)

    @property
    def attached(self) -> bool:
        return (
            self._target_runtime is not None
            and getattr(self._target_runtime, self._attr_name, None) is self
        )

    def detach(self) -> None:
        """Detach cleanly from the target runtime with zero residual side effects."""
        if self._target_runtime is None:
            return
        if self._had_prev_attr:
            setattr(self._target_runtime, self._attr_name, self._prev_attr_val)
        elif hasattr(self._target_runtime, self._attr_name):
            delattr(self._target_runtime, self._attr_name)
        self._target_runtime = None

    def get_layer_capacities(self) -> List[int]:
        """Return live per-layer Head 0 slot capacities for oMLX SlotCache allocation."""
        return [int(c) for c in self.engine.capacities]

    def get_cold_penalty_vec(self, layer_idx: int, slots_obj: Any = None) -> np.ndarray:
        st = None if slots_obj is None else _to_numpy_slot_table(slots_obj)
        return self.engine.get_cold_penalty_vector(layer_idx, slot_table=st)

    def propose_speculative_step(
        self,
        context_tail: Sequence[int],
        mtp_step_alphas: Optional[Sequence[float]] = None,
        mtp_draft_tokens: Optional[Sequence[int]] = None,
        candidate_nodes: Optional[Sequence[DraftTreeNode]] = None,
        head2_pred_scores: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        return self.engine.propose_draft_tree(
            context_tail=context_tail,
            mtp_step_alphas=mtp_step_alphas,
            mtp_draft_tokens=mtp_draft_tokens,
            candidate_nodes=candidate_nodes,
            head2_pred_scores=head2_pred_scores,
        )

    def route_scores(
        self,
        layer_idx: int,
        scores: Any,
        base_bias: Any,
        slots_obj: Any,
        topk: int,
        route_scale: float = 1.0,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
    ) -> Tuple[Any, Any]:
        """Score+bias layer routing compatible with DeepSeek/GLM/Mistral decode_moe."""
        sc_np, was_foreign = _to_numpy_f32(scores)
        bias_np, _ = _to_numpy_f32(base_bias)
        st_np = _to_numpy_slot_table(slots_obj)
        idx, w = self.engine.route_single_layer(
            layer_idx=layer_idx,
            scores_or_logits=sc_np,
            slot_table=st_np,
            bias=bias_np,
            depths=depths,
            path_probs=path_probs,
            route_scale=route_scale,
        )
        if was_foreign and type(scores).__module__.startswith("mlx"):
            import mlx.core as mx

            return mx.array(idx), mx.array(w)
        return idx, w

    def route_softmax(
        self,
        layer_idx: int,
        logits: Any,
        slots_obj: Any,
        topk: int,
        norm_topk_prob: bool = True,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
    ) -> Tuple[Any, Any]:
        """Logit-space softmax layer routing compatible with Qwen4 MoE."""
        lg_np, was_foreign = _to_numpy_f32(logits)
        st_np = _to_numpy_slot_table(slots_obj)
        idx, w = self.engine.route_single_layer(
            layer_idx=layer_idx,
            scores_or_logits=lg_np,
            slot_table=st_np,
            bias=None,
            depths=depths,
            path_probs=path_probs,
        )
        if was_foreign and type(logits).__module__.startswith("mlx"):
            import mlx.core as mx

            return mx.array(idx), mx.array(w)
        return idx, w

    def commit_speculative_step(
        self,
        accepted_tokens: Sequence[int],
        proposed_draft_len: Optional[int] = None,
        layer_scores_or_logits: Optional[Sequence[np.ndarray]] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> CommitSpineResult:
        return self.engine.commit_accepted_spine(
            accepted_tokens=accepted_tokens,
            proposed_draft_len=proposed_draft_len,
            layer_scores_or_logits=layer_scores_or_logits,
            layer_biases=layer_biases,
        )

    def telemetry_snapshot(self) -> UnifiedTelemetrySnapshot:
        return self.engine.telemetry_snapshot()


def attach_to_omlx_runtime(
    engine: UnifiedLuckyRouteEngine,
    runtime_or_model: Optional[Any] = None,
    attr_name: str = "luckyroute_unified",
) -> OMLXUnifiedAdapter:
    """Attach a ``UnifiedLuckyRouteEngine`` to an ``omlx`` runtime or model handle.

    Safe to call on CPU (no GPU/MLX execution). If ``runtime_or_model`` exposes
    a ``set_layer_capacities`` method, initializes its per-layer slot capacities
    immediately under exact slot conservation.
    """
    adapter = OMLXUnifiedAdapter(
        engine=engine,
        target_runtime=runtime_or_model,
        attr_name=attr_name,
    )
    if runtime_or_model is not None and hasattr(runtime_or_model, "set_layer_capacities"):
        setter = getattr(runtime_or_model, "set_layer_capacities")
        if callable(setter):
            setter(adapter.get_layer_capacities())
    return adapter
