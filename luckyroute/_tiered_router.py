from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from luckyroute.dynamic_router import EntropyGateConfig, compute_entropy_concentration_gate, compute_softmax_entropy_gate
from luckyroute._tiered_types import TIER_COLD_SSD, TIER_WARM_2BIT


def _run_stage(base_v: np.ndarray, pen_mat: np.ndarray, rs: np.ndarray, topk: int) -> np.ndarray:
    nb, ne = base_v.shape
    chosen = np.empty((nb, topk), dtype=np.uint32)
    for b in range(nb):
        taken, bv, pv = np.zeros(ne, dtype=bool), base_v[b], pen_mat[b]
        for k in range(topk):
            bi = int(np.argmax(np.where(taken, np.float32(-np.inf), bv - rs[k] * pv)))
            chosen[b, k], taken[bi] = np.uint32(bi), True
    return chosen


def _route_common(vals: np.ndarray, probs: np.ndarray, gate: np.ndarray, tier_map: np.ndarray, delta_2bit: np.ndarray | float, delta_ssd: np.ndarray | float, topk: int, pos_scale: Optional[np.ndarray], rank_scale: Optional[np.ndarray], batch_union: bool, norm_weight: bool, route_scale: float) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.atleast_2d(np.asarray(vals, dtype=np.float32))
    probs = np.atleast_2d(np.asarray(probs, dtype=np.float32))
    squeeze = np.asarray(vals).ndim == 1
    nb, ne = sc.shape
    tm = np.asarray(tier_map, dtype=np.uint8)
    if tm.shape != (ne,): raise ValueError(f"tier_map shape {tm.shape} != ({ne},)")
    d2, dssd = np.broadcast_to(np.asarray(delta_2bit, dtype=np.float32), (ne,)), np.broadcast_to(np.asarray(delta_ssd, dtype=np.float32), (ne,))
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
    is_t1, is_t2 = tm == np.uint8(TIER_WARM_2BIT), tm == np.uint8(TIER_COLD_SSD)
    base_pen = np.where(is_t1 & (d2 > 0), d2, np.where(is_t2 & (dssd > 0), dssd, np.float32(0.0))).astype(np.float32)
    pen1 = np.where(base_pen[None, :] > 0, base_pen[None, :] * ps[:, None] * gate, np.float32(0.0)).astype(np.float32)
    chosen = _run_stage(sc, pen1, rs, topk)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool); picked[chosen.reshape(-1)] = True; picked_ssd = picked & is_t2
        if bool(np.any(picked_ssd)):
            chosen = _run_stage(sc, np.where(picked_ssd[None, :], np.float32(0.0), pen1).astype(np.float32), rs, topk)
    out_w = np.empty((nb, topk), dtype=np.float32)
    eps, rscale = np.float32(1e-20), np.float32(route_scale)
    for b in range(nb):
        if norm_weight:
            wsum = np.float32(sum(np.float32(probs[b, int(chosen[b, j])]) for j in range(topk)))
            inv = np.float32(rscale / np.float32(wsum + eps))
        else: inv = np.float32(1.0)
        for j in range(topk): out_w[b, j] = np.float32(probs[b, int(chosen[b, j])] * inv)
    return (chosen[0], out_w[0]) if squeeze else (chosen, out_w)


def route_three_tier_scores_numpy(scores: np.ndarray, bias: np.ndarray, tier_map: np.ndarray, delta_2bit: np.ndarray | float, delta_ssd: np.ndarray | float, topk: int, pos_scale: Optional[np.ndarray] = None, rank_scale: Optional[np.ndarray] = None, route_scale: float = 1.0, gate_cfg: Optional[EntropyGateConfig] = None, use_entropy_gate: bool = True, batch_union: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    sc, b_vec = np.asarray(scores, dtype=np.float32), np.asarray(bias, dtype=np.float32)
    sc2 = sc[None, :] if sc.ndim == 1 else sc
    gate = compute_entropy_concentration_gate(sc2, bias=b_vec, cfg=gate_cfg or EntropyGateConfig())[0] if use_entropy_gate else np.ones_like(sc2, dtype=np.float32)
    return _route_common(sc + b_vec, sc, gate, tier_map, delta_2bit, delta_ssd, topk, pos_scale, rank_scale, batch_union, True, route_scale)


def route_three_tier_softmax_numpy(logits: np.ndarray, tier_map: np.ndarray, delta_2bit: np.ndarray | float, delta_ssd: np.ndarray | float, topk: int, pos_scale: Optional[np.ndarray] = None, rank_scale: Optional[np.ndarray] = None, gate_cfg: Optional[EntropyGateConfig] = None, use_entropy_gate: bool = True, batch_union: bool = True, norm_topk_prob: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    lg = np.asarray(logits, dtype=np.float32)
    lg2 = lg[None, :] if lg.ndim == 1 else lg
    if use_entropy_gate: gate, _, probs, _ = compute_softmax_entropy_gate(lg2, cfg=gate_cfg or EntropyGateConfig.for_softmax_router())
    else:
        ex = np.exp(np.maximum(lg2 - np.max(lg2, axis=-1, keepdims=True), np.float32(-80.0))).astype(np.float32)
        probs, gate = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32), np.ones_like(lg2, dtype=np.float32)
    return _route_common(lg, probs, gate, tier_map, delta_2bit, delta_ssd, topk, pos_scale, rank_scale, batch_union, norm_topk_prob, 1.0)


class ThreeTierLuckyRouter:
    def __init__(self, router_space: str = "score", gate_cfg: Optional[EntropyGateConfig] = None, use_entropy_gate: bool = True, batch_union: bool = True, rank0_scale: float = 0.65, route_scale: float = 1.0, norm_topk_prob: bool = True) -> None:
        if router_space not in ("score", "softmax"): raise ValueError(f"Unsupported router_space={router_space!r}")
        self.router_space = router_space
        self.gate_cfg = gate_cfg or (EntropyGateConfig.for_softmax_router() if router_space == "softmax" else EntropyGateConfig())
        self.use_entropy_gate, self.batch_union, self.rank0_scale, self.route_scale, self.norm_topk_prob = bool(use_entropy_gate), bool(batch_union), float(rank0_scale), float(route_scale), bool(norm_topk_prob)

    def route(self, scores_or_logits: np.ndarray, tier_map: np.ndarray, delta_2bit: np.ndarray | float, delta_ssd: np.ndarray | float, topk: int, bias: Optional[np.ndarray] = None, pos_scale: Optional[np.ndarray] = None, rank_scale: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        rs = np.array([self.rank0_scale] + [1.0] * (int(topk) - 1), dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
        if self.router_space == "score":
            b_vec = np.zeros(int(scores_or_logits.shape[-1]), dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            return route_three_tier_scores_numpy(scores_or_logits, b_vec, tier_map, delta_2bit, delta_ssd, topk, pos_scale, rs, self.route_scale, self.gate_cfg, self.use_entropy_gate, self.batch_union)
        return route_three_tier_softmax_numpy(scores_or_logits, tier_map, delta_2bit, delta_ssd, topk, pos_scale, rs, self.gate_cfg, self.use_entropy_gate, self.batch_union, self.norm_topk_prob)



