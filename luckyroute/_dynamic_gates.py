"""Token-adaptive entropy- and margin-gated routing for LuckyRoute."""
from __future__ import annotations
import math, ctypes
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from luckyroute._safety import _ordered_top
from luckyroute._fastcore import LIB as _FC_LIB

@dataclass(frozen=True)
class EntropyGateConfig:
    inv_temp: float = 4.0; eta: float = 0.5; g_min: float = 0.35; beta: float = 1.5; c_min: float = 0.35; c_max: float = 3.0
    def as_array(self) -> np.ndarray:
        return np.array([self.inv_temp, self.eta, self.g_min, self.beta, self.c_min, self.c_max], dtype=np.float32)
    @classmethod
    def for_softmax_router(cls) -> "EntropyGateConfig":
        return cls(1.0, 0.5, 0.35, 0.75, 0.10, 6.0)
    @classmethod
    def pure_entropy(cls, inv_temp: float = 4.0, eta: float = 1.0, g_min: float = 0.20) -> "EntropyGateConfig":
        return cls(inv_temp, eta, g_min, 0.0, 1.0, 1.0)

@dataclass(frozen=True)
class MarginGateConfig:
    tau_margin: float = 0.25; power: float = 1.5; g_min: float = 0.20

def compute_normalized_entropy(z: np.ndarray, inv_temp: float = 4.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    zf = np.asarray(z, dtype=np.float32)
    ne = zf.shape[-1]
    if ne <= 1:
        return np.zeros(zf.shape[:-1], np.float32), np.ones_like(zf, np.float32), np.ones(zf.shape[:-1], np.float32)
    scaled = (zf - np.max(zf, axis=-1, keepdims=True)) * np.float32(inv_temp)
    active = scaled > np.float32(-80.0)
    a = np.where(active, scaled, np.float32(-80.0))
    w = np.where(active, np.exp(a), np.float32(0.0)).astype(np.float32)
    z_sum = np.sum(w, axis=-1, keepdims=True) + np.float32(1e-20)
    ent = np.log(z_sum) - np.sum(w * a, axis=-1, keepdims=True) / z_sum
    h_norm = np.clip(ent * np.float32(1.0 / math.log(float(ne))), np.float32(0.0), np.float32(1.0))[..., 0]
    return h_norm.astype(np.float32), (w / z_sum).astype(np.float32), z_sum[..., 0].astype(np.float32)

def _conc_gate(h_norm, ref_weights, measures, cfg):
    g_ent = np.ones_like(h_norm, np.float32) if cfg.eta == 0.0 else (np.float32(cfg.g_min) + np.float32(1.0 - cfg.g_min) * np.power(np.maximum(h_norm, np.float32(1e-12)), np.float32(cfg.eta)))
    ref = np.sum(ref_weights * measures, axis=-1).astype(np.float32)
    g_conc = np.ones_like(measures, np.float32) if cfg.beta == 0.0 else np.power(np.clip(ref[..., None] / np.maximum(measures, np.float32(1e-6)), np.float32(cfg.c_min), np.float32(cfg.c_max)), np.float32(cfg.beta)).astype(np.float32)
    return (g_ent[..., None] * g_conc).astype(np.float32), ref

def compute_entropy_concentration_gate(scores, bias=None, cfg=None):
    cfg = cfg or EntropyGateConfig()
    sc = np.asarray(scores, dtype=np.float32); sq = sc.ndim == 1; sc2 = sc[None, :] if sq else sc
    h_norm, probs, _ = compute_normalized_entropy(sc2 if bias is None else (sc2 + np.asarray(bias, np.float32)), cfg.inv_temp)
    gate, sc_ref = _conc_gate(h_norm, probs, sc2, cfg)
    return (gate[0], h_norm[0], sc_ref[0]) if sq else (gate, h_norm, sc_ref)

def compute_softmax_entropy_gate(logits, cfg=None):
    cfg = cfg or EntropyGateConfig.for_softmax_router()
    lg = np.asarray(logits, dtype=np.float32); sq = lg.ndim == 1; lg2 = lg[None, :] if sq else lg
    ex = np.exp(np.maximum(lg2 - np.max(lg2, axis=-1, keepdims=True), np.float32(-80.0)))
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    h_norm, p_ent, _ = compute_normalized_entropy(lg2, cfg.inv_temp)
    gate, p_ref = _conc_gate(h_norm, p_ent, probs, cfg)
    return (gate[0], h_norm[0], probs[0], p_ref[0]) if sq else (gate, h_norm, probs, p_ref)

def compute_margin_gate(scores, bias, topk, cfg=None):
    cfg = cfg or MarginGateConfig()
    sc = np.asarray(scores, dtype=np.float32); sq = sc.ndim == 1; sc2 = sc[None, :] if sq else sc
    z = sc2 if bias is None else (sc2 + np.asarray(bias, np.float32)[None, :])
    k_eff = min(topk, z.shape[-1] - 1)
    if k_eff <= 0:
        ones, zeros = np.ones(z.shape[0], np.float32), np.zeros(z.shape[0], np.float32)
        return (ones[0], zeros[0]) if sq else (ones, zeros)
    part = np.partition(z, -(k_eff + 1), axis=-1)[:, -(k_eff + 1):]; part.sort(axis=-1)
    margin = np.maximum(np.mean(part[:, 1:], axis=-1) - part[:, 0], np.float32(0.0)).astype(np.float32)
    g_val = (np.float32(cfg.g_min) + np.float32(1.0 - cfg.g_min) / (np.float32(1.0) + np.power(margin / np.float32(max(cfg.tau_margin, 1e-6)), np.float32(cfg.power)))).astype(np.float32)
    return (g_val[0], margin[0]) if sq else (g_val, margin)

def _greedy_topk_select_row(base_v, pen_v, rank_scale, topk):
    taken = np.zeros(base_v.shape[0], bool); chosen = np.empty(topk, np.uint32)
    for k in range(topk):
        bi = int(np.argmax(np.where(taken, np.float32(-np.inf), base_v - np.float32(rank_scale[k]) * pen_v)))
        chosen[k], taken[bi] = np.uint32(bi), True
    return chosen

def _batch_topk_numpy(base, penalty, resident, rank_scale, topk, batch_union, causal_batch_union):
    nb, ne = base.shape[-2:]
    if not 1 <= topk <= ne: raise ValueError(f"expected 1 <= topk <= {ne}, got {topk}")
    if base.ndim == 2 and rank_scale.ndim == 1 and _FC_LIB is not None and hasattr(_FC_LIB, "fast_dynamic_gates_union_f32"):
        base_c = np.ascontiguousarray(base, np.float32)
        pen_c = np.ascontiguousarray(np.broadcast_to(penalty, (nb, ne)), np.float32)
        res_c = np.ascontiguousarray(resident, np.uint8)
        rs_c = np.ascontiguousarray(rank_scale, np.float32)
        out_idx = np.empty((nb, topk), np.uint32)
        _FC_LIB.fast_dynamic_gates_union_f32(
            nb, ne, topk, int(bool(batch_union)), int(bool(causal_batch_union)),
            base_c.ctypes.data, pen_c.ctypes.data, res_c.ctypes.data, rs_c.ctypes.data, out_idx.ctypes.data,
        )
        return out_idx
    taken = np.zeros(base.shape, bool); idx = np.empty((*base.shape[:-1], topk), np.uint32); rows = np.arange(taken.size // ne)
    for rank in range(topk):
        choice = np.argmax(np.where(taken, -np.inf, base - rank_scale[..., rank, None, None] * penalty), axis=-1)
        idx[..., rank] = choice; taken.reshape(-1, ne)[rows, choice.ravel()] = True
    if not batch_union or (nb == 1 and not causal_batch_union): return idx
    all_hot = resident[idx].all() if base.ndim == 2 else np.take_along_axis(resident[..., None, :], idx, axis=-1).all(axis=(-1, -2), keepdims=True)
    if np.all(all_hot): return idx
    picked = np.logical_or.accumulate(taken, axis=-2) if causal_batch_union else taken.any(axis=-2, keepdims=True)
    keys = np.where(picked | resident[..., None, :], base, -np.inf)
    stage2 = (_ordered_top(keys, topk) if (topk <= 12 and ne >= 64 and keys.size >= 8 * ne and not np.isnan(keys).any()) else np.argsort(-keys, axis=-1, kind="stable")[..., :topk]).astype(np.uint32)
    return stage2 if base.ndim == 2 else np.where(all_hot, idx, stage2)

def _finish_scores(sc, out_idx, route_scale):
    chosen = np.take_along_axis(sc, out_idx.astype(np.int64), axis=-1)
    return out_idx, (chosen * (np.float32(route_scale) / (np.sum(chosen, axis=-1, keepdims=True) + np.float32(1e-20)))).astype(np.float32)

def _prep_route(arr, bias, cold_pen, slot_table, nb, pos_scale, rank_scale, topk):
    arr2 = arr[None, :] if arr.ndim == 1 else arr
    st = np.asarray(slot_table); in_ram = st if st.dtype == np.bool_ else (st >= 0)
    cp = np.asarray(cold_pen, np.float32)
    ps = np.ones(nb, np.float32) if pos_scale is None else np.asarray(pos_scale, np.float32)
    rs = np.ones(topk, np.float32) if rank_scale is None else np.asarray(rank_scale, np.float32)
    b_vec = None if bias is None else np.asarray(bias, np.float32)
    return arr2, b_vec, (~in_ram) & (cp > 0), cp, ps, rs

def route_entropy_gated_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, pos_scale=None, rank_scale=None, route_scale=1.0, gate_cfg=None, batch_union=True, causal_batch_union=False):
    sc = np.asarray(scores, np.float32); nb = 1 if sc.ndim == 1 else sc.shape[0]
    sc2, b_vec, cmask, cp, ps, rs = _prep_route(sc, bias, cold_pen, slot_table, nb, pos_scale, rank_scale, topk)
    gate, _, _ = compute_entropy_concentration_gate(sc2, b_vec, gate_cfg)
    pen1 = np.where(cmask[None, :], cp[None, :] * ps[:, None] * gate, np.float32(0.0)).astype(np.float32)
    return _finish_scores(sc2, _batch_topk_numpy(sc2 + b_vec[None, :], pen1, slot_table >= 0 if np.asarray(slot_table).dtype != np.bool_ else np.asarray(slot_table), rs, topk, batch_union, causal_batch_union), route_scale)

def route_softmax_entropy_gated_batch_union_numpy(logits, cold_pen, slot_table, topk, pos_scale=None, rank_scale=None, gate_cfg=None, batch_union=True, norm_topk_prob=True, causal_batch_union=False):
    lg = np.asarray(logits, np.float32); nb = 1 if lg.ndim == 1 else lg.shape[0]
    lg2, _, cmask, cp, ps, rs = _prep_route(lg, None, cold_pen, slot_table, nb, pos_scale, rank_scale, topk)
    gate, _, probs, _ = compute_softmax_entropy_gate(lg2, gate_cfg)
    pen1 = np.where(cmask[None, :], cp[None, :] * ps[:, None] * gate, np.float32(0.0)).astype(np.float32)
    st = np.asarray(slot_table); in_ram = st if st.dtype == np.bool_ else (st >= 0)
    out_idx = _batch_topk_numpy(lg2, pen1, in_ram, rs, topk, batch_union, causal_batch_union)
    chosen = np.take_along_axis(probs, out_idx.astype(np.int64), axis=-1)
    return out_idx, (chosen / (np.sum(chosen, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32) if norm_topk_prob else chosen.astype(np.float32)

def route_margin_gated_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, pos_scale=None, rank_scale=None, route_scale=1.0, gate_cfg=None, batch_union=True, causal_batch_union=False):
    sc = np.asarray(scores, np.float32); nb = 1 if sc.ndim == 1 else sc.shape[0]
    sc2, b_vec, cmask, cp, ps, rs = _prep_route(sc, bias, cold_pen, slot_table, nb, pos_scale, rank_scale, topk)
    g_margin, _ = compute_margin_gate(sc2, b_vec, topk, gate_cfg)
    pen1 = np.where(cmask[None, :], cp[None, :] * (ps * g_margin)[:, None], np.float32(0.0)).astype(np.float32)
    st = np.asarray(slot_table); in_ram = st if st.dtype == np.bool_ else (st >= 0)
    return _finish_scores(sc2, _batch_topk_numpy(sc2 + b_vec[None, :], pen1, in_ram, rs, topk, batch_union, causal_batch_union), route_scale)

class _BaseGatedLuckyRoute:
    def __init__(self, gate_cfg, batch_union=True, spec_anchor_scale=0.85, spec_pos_slope=0.15, rank_scales=None, causal_batch_union=False):
        self.gate_cfg, self.batch_union, self.causal_batch_union = gate_cfg, bool(batch_union), bool(causal_batch_union)
        self.spec_anchor_scale, self.spec_pos_slope, self.rank_scales = float(spec_anchor_scale), float(spec_pos_slope), rank_scales
    def _pos_scale(self, nb): return np.ones(1, np.float32) if (nb <= 1 and not (self.batch_union and self.causal_batch_union)) else (self.spec_anchor_scale + self.spec_pos_slope * np.arange(nb, dtype=np.float32)).astype(np.float32)
    def _rank_scale(self, topk): return np.ones(topk, np.float32) if self.rank_scales is None else (np.array(self.rank_scales, np.float32) if len(self.rank_scales) == topk else np.array([float(self.rank_scales[0])] + [1.0] * (topk - 1), np.float32))

class EntropyGatedLuckyRoute(_BaseGatedLuckyRoute):
    name: str = "EntropyGatedLuckyRoute"
    def __init__(self, gate_cfg=None, batch_union=True, spec_anchor_scale=0.85, spec_pos_slope=0.15, rank_scales=None, causal_batch_union=False): super().__init__(gate_cfg or EntropyGateConfig(), batch_union, spec_anchor_scale, spec_pos_slope, rank_scales, causal_batch_union)
    def route_scores(self, scores, bias, cold_pen, slot_table, topk, route_scale=1.0): nb = 1 if scores.ndim == 1 else int(scores.shape[0]); return route_entropy_gated_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, self._pos_scale(nb), self._rank_scale(topk), route_scale, self.gate_cfg, self.batch_union, self.causal_batch_union)
    def route_softmax(self, logits, cold_pen, slot_table, topk, norm_topk_prob=True): nb = 1 if logits.ndim == 1 else int(logits.shape[0]); return route_softmax_entropy_gated_batch_union_numpy(logits, cold_pen, slot_table, topk, self._pos_scale(nb), self._rank_scale(topk), self.gate_cfg, self.batch_union, norm_topk_prob, self.causal_batch_union)

class MarginGatedLuckyRoute(_BaseGatedLuckyRoute):
    name: str = "MarginGatedLuckyRoute"
    def __init__(self, gate_cfg=None, batch_union=True, spec_anchor_scale=0.85, spec_pos_slope=0.15, rank_scales=None, causal_batch_union=False): super().__init__(gate_cfg or MarginGateConfig(), batch_union, spec_anchor_scale, spec_pos_slope, rank_scales, causal_batch_union)
    def route_scores(self, scores, bias, cold_pen, slot_table, topk, route_scale=1.0): nb = 1 if scores.ndim == 1 else int(scores.shape[0]); return route_margin_gated_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, self._pos_scale(nb), self._rank_scale(topk), route_scale, self.gate_cfg, self.batch_union, self.causal_batch_union)
