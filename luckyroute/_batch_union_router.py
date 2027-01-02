"""Multi-tenant batch union router and slot guard."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from luckyroute.dynamic_router import EntropyGateConfig, _greedy_topk_select_row, compute_entropy_concentration_gate, compute_softmax_entropy_gate
from luckyroute._batch_helpers import MultiTenantRouteOutput, MultiTenantRouterConfig, PendingRequest, SlotAccessStats, SlotGuardConfig, bool_mask_to_bitset

REPO_ROOT = Path(__file__).resolve().parents[1]


class MultiTenantBatchUnionRouter:
    def __init__(self, cfg: MultiTenantRouterConfig) -> None:
        self.cfg = cfg
        self.gate_cfg = cfg.gate_cfg or (EntropyGateConfig.for_softmax_router() if cfg.router_space == "softmax" else EntropyGateConfig())
        self.rank_scale = np.ones(cfg.topk, dtype=np.float32)
        self.rank_scale[0] = np.float32(cfg.rank0_scale)
        if cfg.layer_deltas is not None and len(cfg.layer_deltas) != cfg.n_layers:
            raise ValueError("layer_deltas length mismatch")
        self.layer_deltas = np.zeros(cfg.n_layers, dtype=np.float32) if cfg.layer_deltas is None else np.asarray(cfg.layer_deltas, dtype=np.float32)

    def _norm_weights(self, arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        if self.cfg.router_space == "score":
            chosen = np.take_along_axis(arr, idx.astype(np.int64), axis=-1)
            return (chosen * (np.float32(self.cfg.route_scale) / (np.sum(chosen, axis=-1, keepdims=True) + np.float32(1e-20)))).astype(np.float32)
        probs = np.exp(np.maximum(arr - np.max(arr, axis=-1, keepdims=True), np.float32(-80.0)))
        probs = probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-20))
        chosen_p = np.take_along_axis(probs, idx.astype(np.int64), axis=-1)
        if self.cfg.norm_topk_prob:
            chosen_p = chosen_p / (np.sum(chosen_p, axis=-1, keepdims=True) + np.float32(1e-20))
        return (chosen_p * np.float32(self.cfg.route_scale)).astype(np.float32)

    def _exact_route(self, scores_or_logits: np.ndarray, bias: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        if arr.ndim == 1: arr = arr[None, :]
        nb, ne, topk = arr.shape[0], arr.shape[1], self.cfg.topk
        zeros_pen, ones_rs = np.zeros(ne, dtype=np.float32), np.ones(topk, dtype=np.float32)
        base_mat = arr + (np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32))[None, :] if self.cfg.router_space == "score" else arr
        out_idx = np.stack([_greedy_topk_select_row(base_mat[b], zeros_pen, ones_rs, topk) for b in range(nb)], axis=0).astype(np.uint32)
        return out_idx, self._norm_weights(arr, out_idx)

    def route_layer(self, layer_idx: int, scores_or_logits: np.ndarray, resident_mask: np.ndarray, bias: Optional[np.ndarray] = None, cold_pen_override: Optional[np.ndarray | float] = None, req_penalty_scale: Optional[np.ndarray | Sequence[float]] = None) -> MultiTenantRouteOutput:
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        if arr.ndim == 1: arr = arr[None, :]
        nb, ne = arr.shape
        in_ram = np.asarray(resident_mask, dtype=np.bool_)
        exact_idx, exact_w = self._exact_route(arr, bias=bias)
        exact_cold = int(np.sum(~in_ram[np.unique(exact_idx)]))
        cp = np.zeros(ne, dtype=np.float32) if self.cfg.lossless else (np.full(ne, float(cold_pen_override), dtype=np.float32) if cold_pen_override is not None and np.ndim(cold_pen_override) == 0 else (np.asarray(cold_pen_override, dtype=np.float32) if cold_pen_override is not None else np.full(ne, float(self.layer_deltas[layer_idx]), dtype=np.float32)))
        req_scale = np.ones(nb, dtype=np.float32) if req_penalty_scale is None else np.asarray(req_penalty_scale, dtype=np.float32).ravel()
        if self.cfg.lossless or float(np.max(cp)) <= 0.0 or float(np.max(req_scale)) <= 0.0:
            return MultiTenantRouteOutput(exact_idx, exact_w, exact_idx, exact_cold, exact_cold, exact_cold, 0, 1.0)
        topk = self.cfg.topk
        if self.cfg.router_space == "score":
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            gate, _, _ = compute_entropy_concentration_gate(arr, b_vec, cfg=self.gate_cfg)
            base_mat = arr + b_vec[None, :]
        else:
            gate, _, _, _ = compute_softmax_entropy_gate(arr, cfg=self.gate_cfg)
            base_mat = arr
        pen1 = np.where((~in_ram)[None, :] & (cp[None, :] > 0.0) & (req_scale[:, None] > 0.0), cp[None, :] * req_scale[:, None] * gate, np.float32(0.0)).astype(np.float32)
        stage1_idx = np.stack([exact_idx[b] if req_scale[b] <= 0.0 else _greedy_topk_select_row(base_mat[b], pen1[b], self.rank_scale, topk) for b in range(nb)], axis=0).astype(np.uint32)
        picked = np.zeros(ne, dtype=bool); picked[stage1_idx.ravel()] = True
        s1_cold = int(np.sum(picked & (~in_ram)))
        if self.cfg.enable_batch_union and nb > 1 and s1_cold > 0:
            pen2 = np.where((in_ram | picked)[None, :], np.float32(0.0), pen1)
            out_idx = np.stack([exact_idx[b] if req_scale[b] <= 0.0 else _greedy_topk_select_row(base_mat[b], pen2[b], self.rank_scale, topk) for b in range(nb)], axis=0).astype(np.uint32)
        else:
            out_idx = stage1_idx
        s2_cold = int(np.sum(~in_ram[np.unique(out_idx)]))
        restored = sum(1 for b in range(nb) for e in (set(map(int, out_idx[b])) - set(map(int, stage1_idx[b]))) & set(map(int, exact_idx[b])) if not in_ram[e])
        agree = sum(len(set(map(int, exact_idx[b])) & set(map(int, out_idx[b]))) for b in range(nb)) / float(nb * topk)
        return MultiTenantRouteOutput(out_idx, self._norm_weights(arr, out_idx), exact_idx, s1_cold, s2_cold, exact_cold, restored, agree)


class MultiTenantSlotGuard:
    def __init__(self, cfg: SlotGuardConfig, initial_resident_masks: Optional[np.ndarray] = None) -> None:
        self.cfg = cfg
        shape = (cfg.n_layers, cfg.n_experts)
        self.resident = np.zeros(shape, dtype=np.bool_)
        self._fast_score, self._slow_score = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
        self._last_step = np.zeros(cfg.n_layers, dtype=np.int64)
        for l_idx in range(cfg.n_layers):
            cap = cfg.capacities[l_idx]
            chosen = np.flatnonzero(initial_resident_masks[l_idx])[:cap] if initial_resident_masks is not None else np.arange(cap)
            self.resident[l_idx, chosen] = True; self._slow_score[l_idx, chosen] = 1.5; self._fast_score[l_idx, chosen] = 0.5

    def resident_bitsets(self) -> np.ndarray:
        return bool_mask_to_bitset(self.resident)

    def compute_expert_values(self, layer_idx: int, active_requests: Sequence[PendingRequest], step: int) -> Tuple[np.ndarray, np.ndarray]:
        lrfu = self.cfg.lrfu_fast_weight * self._fast_score[layer_idx] + (1.0 - self.cfg.lrfu_fast_weight) * self._slow_score[layer_idx]
        support, mt_util = np.zeros(self.cfg.n_experts, dtype=np.int32), np.zeros(self.cfg.n_experts, dtype=np.float64)
        res_l = self.resident[layer_idx]
        for req in active_requests:
            slot = req.profile._layer_to_slot.get(layer_idx)
            if slot is None: continue
            pmap = req.profile.activation_probs_for_slot(slot, current_step=step)
            if not pmap: continue
            inv_m = 1.0 / (1.0 + self.cfg.concave_alpha * sum(p for eid, p in pmap.items() if res_l[eid]))
            for eid, p in pmap.items():
                support[eid] += 1; mt_util[eid] += p * inv_m
        values = lrfu + self.cfg.tenant_support_weight * mt_util
        return np.where(support >= self.cfg.core_tenant_threshold, values * self.cfg.core_protection_multiplier, values), support

    def access_batch(self, layer_idx: int, batch_expert_union: Iterable[int], active_requests: Sequence[PendingRequest], step: int, batch_hit_counts: Optional[Dict[int, int]] = None) -> SlotAccessStats:
        prev = int(self._last_step[layer_idx])
        if step > prev:
            dt = step - prev
            self._fast_score[layer_idx] *= self.cfg.lrfu_fast_decay ** dt; self._slow_score[layer_idx] *= self.cfg.lrfu_slow_decay ** dt
            self._last_step[layer_idx] = step
        res_l, cap = self.resident[layer_idx], int(self.cfg.capacities[layer_idx])
        unique_exps = sorted({int(e) for e in batch_expert_union if 0 <= int(e) < self.cfg.n_experts})
        pinned = set(unique_exps)
        hits, cold_list = 0, []
        for eid in unique_exps:
            inc = min(float(batch_hit_counts.get(eid, 1)) if batch_hit_counts is not None else 1.0, 3.0)
            self._fast_score[layer_idx, eid] += inc; self._slow_score[layer_idx, eid] += min(inc, 1.5)
            if res_l[eid]: hits += 1
            else: cold_list.append(eid)
        values, support = self.compute_expert_values(layer_idx, active_requests, step)
        core_prot = int(np.sum(res_l & (support >= self.cfg.core_tenant_threshold)))
        admitted = evicted = bypassed = 0
        cur_count = int(np.sum(res_l))
        if cap == 0: return SlotAccessStats(hits, len(cold_list), 0, 0, len(cold_list), 0)
        for eid in sorted(cold_list, key=lambda e: (-float(values[e]), e)):
            if cur_count < cap: res_l[eid] = True; cur_count += 1; admitted += 1; continue
            evictable = [int(v) for v in np.flatnonzero(res_l) if int(v) not in pinned]
            if not evictable: bypassed += 1; continue
            victim = min(evictable, key=lambda v: (float(values[v]), -v))
            if float(values[eid]) >= self.cfg.admission_hysteresis * float(values[victim]):
                res_l[victim] = False; res_l[eid] = True; admitted += 1; evicted += 1
            else: bypassed += 1
        return SlotAccessStats(hits, len(cold_list), admitted, evicted, bypassed, core_prot)


class StockLFUSlotCache:
    def __init__(self, n_layers: int, n_experts: int, capacities: Sequence[int], decay: float = 0.90, initial_resident_masks: Optional[np.ndarray] = None) -> None:
        self.n_layers, self.n_experts, self.capacities, self.decay = int(n_layers), int(n_experts), tuple(int(c) for c in capacities), float(decay)
        shape = (self.n_layers, self.n_experts)
        self.resident, self._freq, self._last_step = np.zeros(shape, dtype=np.bool_), np.zeros(shape, dtype=np.float64), np.zeros(self.n_layers, dtype=np.int64)
        for l_idx in range(self.n_layers):
            cap = self.capacities[l_idx]
            chosen = np.flatnonzero(initial_resident_masks[l_idx])[:cap] if initial_resident_masks is not None else np.arange(cap)
            self.resident[l_idx, chosen] = True; self._freq[l_idx, chosen] = 1.0

    def access_batch(self, layer_idx: int, batch_expert_union: Iterable[int], step: int) -> Tuple[int, int, int]:
        prev = int(self._last_step[layer_idx])
        if step > prev:
            self._freq[layer_idx] *= self.decay ** (step - prev); self._last_step[layer_idx] = step
        res_l, cap = self.resident[layer_idx], self.capacities[layer_idx]
        unique_exps = sorted({int(e) for e in batch_expert_union if 0 <= int(e) < self.n_experts})
        pinned = set(unique_exps)
        hits, cold = 0, []
        for eid in unique_exps:
            self._freq[layer_idx, eid] += 1.0
            if res_l[eid]: hits += 1
            else: cold.append(eid)
        admitted, cur_count = 0, int(np.sum(res_l))
        for eid in cold:
            if cur_count < cap: res_l[eid] = True; cur_count += 1; admitted += 1; continue
            evictable = [int(v) for v in np.flatnonzero(res_l) if int(v) not in pinned]
            if evictable:
                victim = min(evictable, key=lambda v: (float(self._freq[layer_idx, v]), -v))
                res_l[victim] = False; res_l[eid] = True; admitted += 1
        return hits, len(cold), admitted
