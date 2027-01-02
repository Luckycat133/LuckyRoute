"""Unified LuckyRoute Runtime Engine."""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from luckyroute._tree_path import path_depths, tree_selection
from luckyroute.burst_spec import (
    MODEL_PROFILES, AdaptiveBurstController, BurstControllerConfig, BurstDecision,
    MoEHardwareProfile, PrunedTreePlan, SAMDraftMatch, SuffixAutomatonDrafter,
    TreeBatchUnionRouter, make_tree_depth_scale,
)
from luckyroute.dynamic_router import (
    EntropyGateConfig, EntropyGatedLuckyRoute,
    compute_entropy_concentration_gate, compute_softmax_entropy_gate,
)
from luckyroute.online_luckyroute import (
    CoActivationCliqueCache, CoActivationCliqueConfig, OnlineLuckyRouteConfig,
    ZeroShotSensitivityConfig, ZeroShotSensitivityProxy,
)

VALID_MODES = ('calibrated', 'zero_shot_online', 'burst_co_design')

@dataclass(frozen=True)
class UnifiedEngineConfig:
    n_layers: int; n_experts: int; topk: int; total_slots: int; cap_lo: int; cap_hi: int
    mode: str = 'burst_co_design'; enabled: bool = True; router_space: str = 'score'; model_name: str = 'CustomMoE'
    decoder_block_indices: Optional[Tuple[int, ...]] = None; n_decoder_blocks: Optional[int] = None
    calibrated_capacities: Optional[Tuple[int, ...]] = None; calibrated_deltas: Optional[Tuple[float, ...]] = None
    use_online_calibration: bool = True; use_entropy_gating: bool = True; use_clique_cache: bool = True
    use_adaptive_burst: bool = True; use_tree_pruning: bool = True; use_sam_drafter: bool = True
    batch_union: bool = True; empty_slot_exact_warmup: bool = True
    route_scale: float = 1.0; norm_topk_prob: bool = True
    rank0_shallow_scale: float = 0.55; rank0_mid_scale: float = 0.75; rank0_deep_scale: float = 1.0
    tree_max_nodes: int = 16; tree_anchor_scale: float = 0.85; tree_depth_slope: float = 0.12
    tree_max_depth_scale: float = 2.25; tree_confidence_beta: float = 0.35; tree_lambda_io: Optional[float] = None
    sam_min_match_len: int = 3; rebalance_interval: int = 4
    hw_profile: Optional[MoEHardwareProfile] = None; gate_cfg: Optional[EntropyGateConfig] = None
    sensitivity_cfg: Optional[ZeroShotSensitivityConfig] = None; online_cfg: Optional[OnlineLuckyRouteConfig] = None
    clique_cfg: Optional[CoActivationCliqueConfig] = None; burst_cfg: Optional[BurstControllerConfig] = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES: raise ValueError(f'Unsupported mode {self.mode!r}')
        if self.router_space not in ('score', 'softmax'): raise ValueError(f'Unsupported router_space {self.router_space!r}')
        if self.n_layers <= 0 or self.n_experts <= 0 or self.topk <= 0: raise ValueError('dims must be positive')
        if self.topk > self.n_experts: raise ValueError(f'topk={self.topk} > n_experts={self.n_experts}')
        if not 1 <= self.tree_max_nodes <= 16: raise ValueError(f'tree_max_nodes={self.tree_max_nodes}')
        if not (self.n_layers * self.cap_lo <= self.total_slots <= self.n_layers * self.cap_hi):
            raise ValueError(f'Infeasible total_slots={self.total_slots}')

    @classmethod
    def from_hardware_profile(cls, profile: str | MoEHardwareProfile, mode: str = 'burst_co_design', enabled: bool = True,
            resident_fraction: Optional[float] = None, calibrated_capacities: Optional[Sequence[int]] = None,
            calibrated_deltas: Optional[Sequence[float]] = None, use_online_calibration: Optional[bool] = None,
            target_miss_rate: Optional[float] = None, lam_miss_init: float = 0.15, rebalance_interval: int = 4) -> 'UnifiedEngineConfig':
        hw = MODEL_PROFILES[profile] if isinstance(profile, str) else profile
        rf = hw.resident_fraction if resident_fraction is None else float(resident_fraction)
        cap_lo = max(hw.topk * 2, int(round(hw.n_experts * max(0.15, rf * 0.55))))
        cap_hi = min(hw.n_experts, max(cap_lo + 1, int(round(hw.n_experts * min(1.0, rf * 1.65)))))
        total_slots = int(np.clip(round(hw.n_layers * hw.n_experts * rf), hw.n_layers * cap_lo, hw.n_layers * cap_hi))
        router_space = 'softmax' if hw.penalty_space == 'logit' else 'score'
        ocfg = OnlineLuckyRouteConfig(hw.n_layers, hw.n_experts, hw.topk, total_slots, cap_lo, cap_hi, router_space,
            lam_miss_init=lam_miss_init, target_miss_rate=target_miss_rate, rebalance_interval=rebalance_interval)
        return cls(hw.n_layers, hw.n_experts, hw.topk, total_slots, cap_lo, cap_hi, mode=mode, enabled=enabled,
            router_space=router_space, model_name=hw.name,
            calibrated_capacities=None if calibrated_capacities is None else tuple(int(c) for c in calibrated_capacities),
            calibrated_deltas=None if calibrated_deltas is None else tuple(float(d) for d in calibrated_deltas),
            use_online_calibration=(mode != 'calibrated') if use_online_calibration is None else bool(use_online_calibration),
            rebalance_interval=rebalance_interval, hw_profile=hw, online_cfg=ocfg)

    @classmethod
    def from_calibrated_profile(cls, profile_path: Path | str, profile_name: str, mode: str = 'calibrated',
            enabled: bool = True, hw_profile: Optional[MoEHardwareProfile] = None) -> 'UnifiedEngineConfig':
        data = json.loads(Path(profile_path).read_text())
        prof = data['profiles'][profile_name]
        deltas_raw, caps_raw = prof.get('deltas'), (prof.get('caps') if prof.get('caps') is not None else prof.get('caps_050'))
        n_layers = int(data.get('n_layers') or (len(deltas_raw) if deltas_raw else (len(caps_raw) if caps_raw else 40)))
        model_type = str(data.get('model_type') or 'deepseek_v41')
        n_experts, topk = int(data.get('n_experts', 384 if model_type == 'deepseek_v41' else 256)), int(data.get('topk', 6 if model_type == 'deepseek_v41' else 8))
        router_space = 'softmax' if str(data.get('penalty_space', 'score')) == 'logit' else 'score'
        if caps_raw is not None:
            caps_tuple = tuple(int(c) for c in caps_raw)
            total_slots, cap_lo = int(sum(caps_tuple)), min(caps_tuple)
            cap_hi = max(max(caps_tuple), min(n_experts, cap_lo + 1))
        else:
            rf = float(prof.get('caps_resident_fraction', data.get('resident_fraction', 0.50)))
            per_l = int(round(n_experts * rf))
            caps_tuple, total_slots = tuple(per_l for _ in range(n_layers)), per_l * n_layers
            cap_lo = max(topk * 2, int(round(n_experts * max(0.15, rf * 0.55))))
            cap_hi = min(n_experts, max(cap_lo + 1, int(round(n_experts * min(1.0, rf * 1.65)))))
        deltas_tuple = tuple(float(d) for d in deltas_raw) if deltas_raw is not None else tuple(0.0 for _ in range(n_layers))
        return cls(n_layers, n_experts, topk, total_slots, cap_lo, cap_hi, mode=mode, enabled=enabled, router_space=router_space,
            model_name=str(data.get('model_name') or data.get('model') or model_type), calibrated_capacities=caps_tuple,
            calibrated_deltas=deltas_tuple, use_online_calibration=(mode != 'calibrated'), hw_profile=hw_profile)

@dataclass(frozen=True)
class DraftProposal:
    draft_len: int; verify_nodes: int; proposal_mode: str; token_ids: np.ndarray; parent_indices: np.ndarray
    depths: np.ndarray; path_probs: np.ndarray; tree_attention_mask: np.ndarray; expected_accepted: float
    sam_match: Optional[SAMDraftMatch] = None; burst_decision: Optional[BurstDecision] = None; pruned_tree: Optional[PrunedTreePlan] = None

@dataclass
class VerifyBatchRoutingResult:
    layer_indices: List[np.ndarray]; layer_weights: List[np.ndarray]; cold_union_per_layer: List[int]
    refs_per_layer: List[int]; total_cold_union: int; total_refs: int; hit_rate: float
    prefetched_by_layer: List[List[int]]; exact_identity: bool; warmup_exact_layers: int

@dataclass(frozen=True)
class CommitSpineResult:
    accepted_tokens: Tuple[int, ...]; accepted_count: int; observed_accept_rate: float
    rebalanced: bool; slots_moved: int; evictions_on_resize: int; step_count: int

@dataclass(frozen=True)
class UnifiedTelemetrySnapshot:
    model_name: str; mode: str; enabled: bool; step_count: int; total_slots: int; allocated_slots: int
    capacities: Tuple[int, ...]; deltas: Tuple[float, ...]; mean_hit_rate: float; ema_hit_rate: float
    ema_accept_rate: float; current_draft_len: int; sam_triggers: int; total_slots_moved: int
    total_prefetches_issued: int; prefetch_immediate_precision: float; prefetch_window_precision: float
    clique_switch_events: int; clique_memory_bytes: int; regret_certificate: Optional[Dict[str, float]] = None
    def to_dict(self) -> Dict[str, Any]: return asdict(self)

def _greedy_topk_row(base_row: np.ndarray, pen_row: np.ndarray, rank_scale: np.ndarray, topk: int) -> np.ndarray:
    taken, chosen = np.zeros(base_row.shape[0], dtype=bool), np.empty(topk, dtype=np.uint32)
    for k in range(topk):
        bi = int(np.argmax(np.where(taken, np.float32(-np.inf), base_row - np.float32(rank_scale[k]) * pen_row)))
        chosen[k], taken[bi] = np.uint32(bi), True
    return chosen

def _norm_weights(src: np.ndarray, idx: np.ndarray, scale: float, do_norm: bool) -> np.ndarray:
    nb, topk = idx.shape
    out = np.empty((nb, topk), dtype=np.float32)
    eps, sc = np.float32(1e-20), np.float32(scale)
    for b in range(nb):
        if do_norm:
            wsum = np.float32(sum(np.float32(src[b, int(idx[b, j])]) for j in range(topk)))
            inv = np.float32(sc / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk): out[b, j] = np.float32(src[b, int(idx[b, j])] * inv)
    return out

def route_exact_identity_scores_numpy(scores: np.ndarray, bias: np.ndarray, topk: int, route_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze: sc = sc[None, :]
    nb, ne = sc.shape
    base_v = (sc + np.asarray(bias, dtype=np.float32)[None, :]).astype(np.float32)
    zero_pen, ones_rank = np.zeros(ne, dtype=np.float32), np.ones(topk, dtype=np.float32)
    out_idx = np.stack([_greedy_topk_row(base_v[b], zero_pen, ones_rank, topk) for b in range(nb)])
    out_w = _norm_weights(sc, out_idx, route_scale, True)
    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)

def route_exact_identity_softmax_numpy(logits: np.ndarray, topk: int, norm_topk_prob: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze: lg = lg[None, :]
    nb, ne = lg.shape
    ex = np.exp(np.maximum(lg - np.max(lg, axis=-1, keepdims=True), np.float32(-80.0))).astype(np.float32)
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    out_idx = np.stack([_greedy_topk_row(lg[b], np.zeros(ne, dtype=np.float32), np.ones(topk, dtype=np.float32), topk) for b in range(nb)])
    out_w = _norm_weights(probs, out_idx, 1.0, bool(norm_topk_prob))
    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)

def route_unified_tree_entropy_batch_union_numpy(scores_or_logits: np.ndarray, cold_pen: np.ndarray, slot_table: np.ndarray, topk: int,
        *, router_space: str = 'score', bias: Optional[np.ndarray] = None, node_depth: Optional[np.ndarray] = None,
        depth_scale: Optional[np.ndarray] = None, branch_weight: Optional[np.ndarray] = None, rank_scale: Optional[np.ndarray] = None,
        gate_cfg: Optional[EntropyGateConfig] = None, use_entropy_gating: bool = True, route_scale: float = 1.0,
        norm_topk_prob: bool = True, batch_union: bool = True, parent_indices: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(scores_or_logits, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze: arr = arr[None, :]
    nb, ne = arr.shape
    if parent_indices is not None:
        node_depth = path_depths(parent_indices, nb, node_depth)
        if isinstance(topk, (bool, np.bool_)) or not isinstance(topk, (int, np.integer)) or not 1 <= topk <= ne:
            raise ValueError(f'topk must be an integer in [1, {ne}], got {topk!r}')
    cp, st = np.asarray(cold_pen, dtype=np.float32), np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)
    if not np.any((~in_ram) & (cp > np.float32(0.0))):
        if router_space == 'softmax': idx, w = route_exact_identity_softmax_numpy(arr, topk=topk, norm_topk_prob=norm_topk_prob)
        else:
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            idx, w = route_exact_identity_scores_numpy(arr, b_vec, topk=topk, route_scale=route_scale)
        return (idx[0], w[0]) if squeeze else (idx, w)
    nd = np.arange(nb, dtype=np.uint32) if node_depth is None else np.asarray(node_depth, dtype=np.uint32)
    ds = make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1)) if depth_scale is None else np.asarray(depth_scale, dtype=np.float32)
    bw = np.ones(nb, dtype=np.float32) if branch_weight is None else np.asarray(branch_weight, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
    node_scale = (ds[np.minimum(nd, np.uint32(len(ds) - 1))] * bw).astype(np.float32)
    if router_space == 'softmax':
        base_mat = arr
        ex = np.exp(np.maximum(arr - np.max(arr, axis=-1, keepdims=True), np.float32(-80.0))).astype(np.float32)
        weight_src = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        gate = compute_softmax_entropy_gate(arr, cfg=gate_cfg or EntropyGateConfig.for_softmax_router())[0] if use_entropy_gating else np.ones((nb, ne), dtype=np.float32)
    else:
        b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        base_mat, weight_src = (arr + b_vec[None, :]).astype(np.float32), arr
        gate = compute_entropy_concentration_gate(arr, b_vec, cfg=gate_cfg or EntropyGateConfig())[0] if use_entropy_gating else np.ones((nb, ne), dtype=np.float32)
    pen1 = np.where(((~in_ram) & (cp > np.float32(0.0)))[None, :], cp[None, :] * node_scale[:, None] * gate, np.float32(0.0)).astype(np.float32)
    out_idx = tree_selection(base_mat, pen1, in_ram, rs, topk, batch_union, parent_indices)
    out_w = _norm_weights(weight_src, out_idx, route_scale if router_space == 'score' else 1.0, True if router_space == 'score' else bool(norm_topk_prob))
    return (out_idx[0], out_w[0]) if squeeze else (out_idx, out_w)

from luckyroute._unified_init import _UnifiedEngineInitMixin
from luckyroute._unified_proposal import _UnifiedEngineProposalMixin
from luckyroute._unified_routing import _UnifiedEngineRoutingMixin

class UnifiedLuckyRouteEngine(_UnifiedEngineInitMixin, _UnifiedEngineProposalMixin, _UnifiedEngineRoutingMixin):
    """Unified LuckyRoute engine coordinating speculative tree proposal, gated routing, and cache state."""
