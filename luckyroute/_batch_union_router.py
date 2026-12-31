"""Multi-tenant batch union router and slot guard."""


from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from luckyroute.burst_spec import MODEL_PROFILES, MoEHardwareProfile
from luckyroute.dynamic_router import (
    EntropyGateConfig,
    _greedy_topk_select_row,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from luckyroute.online_luckyroute import (
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

from luckyroute._batch_affinity import AffinityBatchScheduler
from luckyroute._batch_helpers import (
    AffinitySchedulerConfig, MultiTenantRouteOutput, MultiTenantRouterConfig,
    PendingRequest, SlotAccessStats, SlotGuardConfig, bool_mask_to_bitset,
)

class MultiTenantBatchUnionRouter:
    """Cross-Tenant Shared-Slot LuckyRoute Router for decode micro-batches (B = 1..16).

    Extends LuckyRoute's 2-stage entropy-gated Batch-Union Free-Ride across *different*
    concurrent requests in the same micro-batch:

      - **Lossless 0.0-ULP Mode** (``cfg.lossless=True`` or ``delta_L == 0``):
        Exact unperturbed top-k routing and weight normalization (``max_abs_diff == 0.0``).
      - **Shared-Slot Cross-Tenant Stage-2 Free-Ride**:
        In Stage 1, each tenant ``b`` in micro-batch ``S`` selects top-k with entropy-gated
        cold penalty ``delta_L * req_penalty_scale[b] * g(x_b, e)`` on ``e not in R_L``.
        Let ``P_1 = union_b I^{(1)}_L(b)`` be the cross-tenant expert union fetched from SSD
        for this micro-batch. In Stage 2, every expert in ``R_L union P_1`` has its penalty
        zeroed to exact ``0.0f`` for ALL tenants while all unpicked cold experts retain
        unchanged penalties, guaranteeing:
          1. **Zero Extra SSD Reads**: ``U_2 \\ R_L subseteq U_1 \\ R_L`` strictly.
          2. **Mixed-SLA 0.0-ULP VIP Isolation**: Any tenant with ``req_penalty_scale[b] == 0``
             gets bit-identical exact routing AND contributes its exact cold experts to ``P_1``
             so co-scheduled peers can free-ride on them for free!
    """

    def __init__(self, cfg: MultiTenantRouterConfig) -> None:
        self.cfg = cfg
        if cfg.gate_cfg is not None:
            self.gate_cfg = cfg.gate_cfg
        elif cfg.router_space == "softmax":
            self.gate_cfg = EntropyGateConfig.for_softmax_router()
        else:
            self.gate_cfg = EntropyGateConfig()

        self.rank_scale = np.ones(cfg.topk, dtype=np.float32)
        self.rank_scale[0] = np.float32(cfg.rank0_scale)

        if cfg.layer_deltas is not None:
            if len(cfg.layer_deltas) != cfg.n_layers:
                raise ValueError(
                    f"layer_deltas length {len(cfg.layer_deltas)} != n_layers {cfg.n_layers}"
                )
            self.layer_deltas = np.asarray(cfg.layer_deltas, dtype=np.float32)
        else:
            self.layer_deltas = np.zeros(cfg.n_layers, dtype=np.float32)

    def _exact_route(
        self,
        scores_or_logits: np.ndarray,
        bias: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact unperturbed top-k selection & normalization matching fused Metal tie-breaking."""
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        nb, ne = arr.shape
        topk = self.cfg.topk
        zeros_pen = np.zeros(ne, dtype=np.float32)
        ones_rs = np.ones(topk, dtype=np.float32)

        if self.cfg.router_space == "score":
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            base_mat = arr + b_vec[None, :]
            out_idx = np.empty((nb, topk), dtype=np.uint32)
            for b in range(nb):
                out_idx[b] = _greedy_topk_select_row(base_mat[b], zeros_pen, ones_rs, topk)
            chosen_sc = np.take_along_axis(arr, out_idx.astype(np.int64), axis=-1)
            w_sum = np.sum(chosen_sc, axis=-1, keepdims=True)
            out_w = (chosen_sc * (np.float32(self.cfg.route_scale) / (w_sum + np.float32(1e-20)))).astype(
                np.float32
            )
            return out_idx, out_w

        # Softmax logit-space router
        out_idx = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            out_idx[b] = _greedy_topk_select_row(arr[b], zeros_pen, ones_rs, topk)
        max_l = np.max(arr, axis=-1, keepdims=True)
        probs = np.exp(np.maximum(arr - max_l, np.float32(-80.0)))
        probs = probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-20))
        chosen_p = np.take_along_axis(probs, out_idx.astype(np.int64), axis=-1)
        if self.cfg.norm_topk_prob:
            chosen_p = chosen_p / (np.sum(chosen_p, axis=-1, keepdims=True) + np.float32(1e-20))
        out_w = (chosen_p * np.float32(self.cfg.route_scale)).astype(np.float32)
        return out_idx, out_w

    def route_layer(
        self,
        layer_idx: int,
        scores_or_logits: np.ndarray,
        resident_mask: np.ndarray,
        bias: Optional[np.ndarray] = None,
        cold_pen_override: Optional[np.ndarray | float] = None,
        req_penalty_scale: Optional[np.ndarray | Sequence[float]] = None,
    ) -> MultiTenantRouteOutput:
        """Route a multi-tenant decode micro-batch [B, E] at MoE layer ``layer_idx``."""
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        nb, ne = arr.shape
        if ne != self.cfg.n_experts:
            raise ValueError(f"Expected n_experts={self.cfg.n_experts}, got {ne}")

        in_ram = np.asarray(resident_mask, dtype=np.bool_)
        if in_ram.shape != (ne,):
            raise ValueError(f"Expected resident_mask shape ({ne},), got {in_ram.shape}")

        exact_idx, exact_w = self._exact_route(arr, bias=bias)
        exact_cold_set = {int(e) for e in exact_idx.ravel() if not in_ram[int(e)]}

        # Determine base per-expert cold penalty
        if self.cfg.lossless:
            cp = np.zeros(ne, dtype=np.float32)
        elif cold_pen_override is not None:
            if np.ndim(cold_pen_override) == 0:
                cp = np.full(ne, float(cold_pen_override), dtype=np.float32)
            else:
                cp = np.asarray(cold_pen_override, dtype=np.float32)
        else:
            cp = np.full(ne, float(self.layer_deltas[layer_idx]), dtype=np.float32)

        if req_penalty_scale is None:
            req_scale = np.ones(nb, dtype=np.float32)
        else:
            req_scale = np.asarray(req_penalty_scale, dtype=np.float32).ravel()
            if req_scale.size != nb:
                raise ValueError(f"req_penalty_scale len {req_scale.size} != batch size {nb}")

        # Fast exact 0.0-ULP path when lossless or all penalties are zero
        if self.cfg.lossless or float(np.max(cp)) <= 0.0 or float(np.max(req_scale)) <= 0.0:
            c_cnt = len(exact_cold_set)
            return MultiTenantRouteOutput(
                indices=exact_idx,
                weights=exact_w,
                exact_indices=exact_idx,
                stage1_cold_union=c_cnt,
                stage2_cold_union=c_cnt,
                exact_cold_union=c_cnt,
                free_ride_restored=0,
                exact_slot_agreement=1.0,
            )

        topk = self.cfg.topk
        if self.cfg.router_space == "score":
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            gate, _, _ = compute_entropy_concentration_gate(arr, b_vec, cfg=self.gate_cfg)
            base_mat = arr + b_vec[None, :]
        else:
            gate, _, _, _ = compute_softmax_entropy_gate(arr, cfg=self.gate_cfg)
            base_mat = arr

        cold_mask = (~in_ram) & (cp > np.float32(0.0))
        pen1_mat = np.where(
            cold_mask[None, :] & (req_scale[:, None] > np.float32(0.0)),
            cp[None, :] * req_scale[:, None] * gate,
            np.float32(0.0),
        ).astype(np.float32)

        # Stage 1: per-tenant entropy-gated routing
        stage1_idx = np.empty((nb, topk), dtype=np.uint32)
        picked = np.zeros(ne, dtype=bool)
        for b in range(nb):
            if req_scale[b] <= np.float32(0.0):
                # Strict 0.0-ULP VIP fast path
                stage1_idx[b] = exact_idx[b]
            else:
                stage1_idx[b] = _greedy_topk_select_row(base_mat[b], pen1_mat[b], self.rank_scale, topk)
            picked[stage1_idx[b]] = True

        stage1_cold_set = {int(e) for e in np.flatnonzero(picked & (~in_ram))}

        # Stage 2: Cross-Tenant Batch-Union Free-Ride
        if self.cfg.enable_batch_union and nb > 1 and len(stage1_cold_set) > 0:
            free_mask = in_ram | picked
            pen2_mat = np.where(free_mask[None, :], np.float32(0.0), pen1_mat)
            out_idx = np.empty((nb, topk), dtype=np.uint32)
            for b in range(nb):
                if req_scale[b] <= np.float32(0.0):
                    out_idx[b] = exact_idx[b]
                else:
                    out_idx[b] = _greedy_topk_select_row(base_mat[b], pen2_mat[b], self.rank_scale, topk)
        else:
            out_idx = stage1_idx

        stage2_cold_set = {int(e) for e in out_idx.ravel() if not in_ram[int(e)]}

        # Normalize output weights from unperturbed router scores/logits
        if self.cfg.router_space == "score":
            chosen_sc = np.take_along_axis(arr, out_idx.astype(np.int64), axis=-1)
            w_sum = np.sum(chosen_sc, axis=-1, keepdims=True)
            out_w = (chosen_sc * (np.float32(self.cfg.route_scale) / (w_sum + np.float32(1e-20)))).astype(
                np.float32
            )
        else:
            max_l = np.max(arr, axis=-1, keepdims=True)
            probs = np.exp(np.maximum(arr - max_l, np.float32(-80.0)))
            probs = probs / (np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-20))
            chosen_p = np.take_along_axis(probs, out_idx.astype(np.int64), axis=-1)
            if self.cfg.norm_topk_prob:
                chosen_p = chosen_p / (np.sum(chosen_p, axis=-1, keepdims=True) + np.float32(1e-20))
            out_w = (chosen_p * np.float32(self.cfg.route_scale)).astype(np.float32)

        # Compute free-ride restoration & exact slot agreement
        free_ride_restored = 0
        agree_slots = 0
        for b in range(nb):
            ex_set = set(int(x) for x in exact_idx[b])
            s1_set = set(int(x) for x in stage1_idx[b])
            s2_set = set(int(x) for x in out_idx[b])
            agree_slots += len(ex_set & s2_set)
            # Cold exact experts missed in Stage 1 and restored in Stage 2 via peer free-ride
            restored = (s2_set - s1_set) & ex_set
            free_ride_restored += sum(1 for e in restored if not in_ram[e])

        return MultiTenantRouteOutput(
            indices=out_idx,
            weights=out_w,
            exact_indices=exact_idx,
            stage1_cold_union=len(stage1_cold_set),
            stage2_cold_union=len(stage2_cold_set),
            exact_cold_union=len(exact_cold_set),
            free_ride_restored=free_ride_restored,
            exact_slot_agreement=float(agree_slots) / float(nb * topk),
        )


class MultiTenantSlotGuard:
    """Working-set-aware shared RAM SlotCache preventing multi-tenant eviction thrashing.

    Protects the active multi-tenant intersection core from mutual eviction via:
      1. Dual-timescale LRFU score (fast recency + slow long-horizon popularity).
      2. Submodular concave multi-tenant coverage utility across active requests Q.
      3. Intersection-core protection multiplier for experts shared by >= core_tenant_threshold
         active tenants.
      4. Intra-step micro-batch pinning (experts used by the current micro-batch are never
         evicted mid-step) + hysteresis-gated admission (transient one-off tail experts stream
         ephemerally rather than evicting protected working-set entries).
    """

    def __init__(
        self,
        cfg: SlotGuardConfig,
        initial_resident_masks: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg
        self.resident: np.ndarray = np.zeros((cfg.n_layers, cfg.n_experts), dtype=np.bool_)
        self._fast_score: np.ndarray = np.zeros((cfg.n_layers, cfg.n_experts), dtype=np.float64)
        self._slow_score: np.ndarray = np.zeros((cfg.n_layers, cfg.n_experts), dtype=np.float64)
        self._last_step: np.ndarray = np.zeros(cfg.n_layers, dtype=np.int64)

        if initial_resident_masks is not None:
            init = np.asarray(initial_resident_masks, dtype=np.bool_)
            if init.shape != (cfg.n_layers, cfg.n_experts):
                raise ValueError(f"initial_resident_masks shape {init.shape} mismatch")
            for l_idx in range(cfg.n_layers):
                cap = cfg.capacities[l_idx]
                ones = np.flatnonzero(init[l_idx])
                chosen = ones[:cap]
                self.resident[l_idx, chosen] = True
                # Seed warm slow-frequency baseline so initial hot core starts protected
                self._slow_score[l_idx, chosen] = 1.5
                self._fast_score[l_idx, chosen] = 0.5
        else:
            for l_idx in range(cfg.n_layers):
                cap = cfg.capacities[l_idx]
                self.resident[l_idx, :cap] = True
                self._slow_score[l_idx, :cap] = 1.5
                self._fast_score[l_idx, :cap] = 0.5

    def resident_bitsets(self) -> np.ndarray:
        """Return uint64 bit-packed resident masks [n_layers, n_words]."""
        return bool_mask_to_bitset(self.resident)

    def _decay_layer(self, layer_idx: int, step: int) -> None:
        prev = int(self._last_step[layer_idx])
        if step > prev:
            dt = step - prev
            self._fast_score[layer_idx] *= self.cfg.lrfu_fast_decay ** dt
            self._slow_score[layer_idx] *= self.cfg.lrfu_slow_decay ** dt
            self._last_step[layer_idx] = step

    def compute_expert_values(
        self,
        layer_idx: int,
        active_requests: Sequence[PendingRequest],
        step: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute protected retention score V_L(e) and active-tenant support count m_L(e)."""
        ne = self.cfg.n_experts
        lrfu = (
            self.cfg.lrfu_fast_weight * self._fast_score[layer_idx]
            + (1.0 - self.cfg.lrfu_fast_weight) * self._slow_score[layer_idx]
        )
        support = np.zeros(ne, dtype=np.int32)
        mt_util = np.zeros(ne, dtype=np.float64)
        res_l = self.resident[layer_idx]
        alpha = self.cfg.concave_alpha

        for req in active_requests:
            slot = req.profile._layer_to_slot.get(layer_idx)
            if slot is None:
                continue
            pmap = req.profile.activation_probs_for_slot(slot, current_step=step)
            if not pmap:
                continue
            # Current resident coverage sigma_r(R_L) for concave diminishing returns
            sigma_r = sum(p for eid, p in pmap.items() if res_l[eid])
            inv_marginal = 1.0 / (1.0 + alpha * sigma_r)
            for eid, p in pmap.items():
                support[eid] += 1
                mt_util[eid] += p * inv_marginal

        values = lrfu + self.cfg.tenant_support_weight * mt_util
        core_mask = support >= self.cfg.core_tenant_threshold
        values = np.where(core_mask, values * self.cfg.core_protection_multiplier, values)
        return values, support

    def access_batch(
        self,
        layer_idx: int,
        batch_expert_union: Iterable[int],
        active_requests: Sequence[PendingRequest],
        step: int,
        batch_hit_counts: Optional[Dict[int, int]] = None,
    ) -> SlotAccessStats:
        """Process one micro-batch's unique expert accesses at layer ``layer_idx``.

        Maintains exact capacity invariant ``sum(resident[layer_idx]) <= capacities[layer_idx]``
        and guarantees no expert in ``batch_expert_union`` is evicted mid-step.
        """
        self._decay_layer(layer_idx, step)
        res_l = self.resident[layer_idx]
        cap = int(self.cfg.capacities[layer_idx])
        unique_exps = sorted({int(e) for e in batch_expert_union if 0 <= int(e) < self.cfg.n_experts})
        pinned_set = set(unique_exps)

        hits = 0
        cold_list: List[int] = []
        for eid in unique_exps:
            weight_inc = float(batch_hit_counts.get(eid, 1)) if batch_hit_counts is not None else 1.0
            # Cap single-step burst increment softly to avoid single-batch skew
            inc = min(weight_inc, 3.0)
            self._fast_score[layer_idx, eid] += inc
            self._slow_score[layer_idx, eid] += min(inc, 1.5)
            if res_l[eid]:
                hits += 1
            else:
                cold_list.append(eid)

        values, support = self.compute_expert_values(layer_idx, active_requests, step)
        core_protected_count = int(np.sum(res_l & (support >= self.cfg.core_tenant_threshold)))

        admitted = 0
        evicted = 0
        bypassed = 0
        cur_count = int(np.sum(res_l))

        if cap == 0:
            return SlotAccessStats(hits, len(cold_list), 0, 0, len(cold_list), 0)

        # Rank cold candidates highest-value first for admission
        cold_list.sort(key=lambda e: (-float(values[e]), e))

        for eid in cold_list:
            if cur_count < cap:
                res_l[eid] = True
                cur_count += 1
                admitted += 1
                continue

            # Find lowest-value non-pinned resident victim
            evictable = np.flatnonzero(res_l)
            victim = -1
            victim_val = math.inf
            for v in evictable:
                vi = int(v)
                if vi in pinned_set:
                    continue
                vv = float(values[vi])
                if vv < victim_val - 1e-15 or (abs(vv - victim_val) <= 1e-15 and (victim < 0 or vi > victim)):
                    victim_val = vv
                    victim = vi

            if victim < 0:
                bypassed += 1
                continue

            # Admission hysteresis gate: avoid thrashing shared working set on one-off cold misses
            if float(values[eid]) >= self.cfg.admission_hysteresis * victim_val:
                res_l[victim] = False
                res_l[eid] = True
                admitted += 1
                evicted += 1
            else:
                bypassed += 1

        return SlotAccessStats(
            hits=hits,
            cold_misses=len(cold_list),
            admitted=admitted,
            evicted=evicted,
            bypassed_streaming=bypassed,
            core_protected_count=core_protected_count,
        )


class StockLFUSlotCache:
    """Standard LFU/LRU SlotCache baseline (no multi-tenant intersection-core guard)."""

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        capacities: Sequence[int],
        decay: float = 0.90,
        initial_resident_masks: Optional[np.ndarray] = None,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.capacities = tuple(int(c) for c in capacities)
        self.decay = float(decay)
        self.resident: np.ndarray = np.zeros((self.n_layers, self.n_experts), dtype=np.bool_)
        self._freq: np.ndarray = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self._last_step: np.ndarray = np.zeros(self.n_layers, dtype=np.int64)

        if initial_resident_masks is not None:
            init = np.asarray(initial_resident_masks, dtype=np.bool_)
            for l_idx in range(self.n_layers):
                chosen = np.flatnonzero(init[l_idx])[: self.capacities[l_idx]]
                self.resident[l_idx, chosen] = True
                self._freq[l_idx, chosen] = 1.0
        else:
            for l_idx in range(self.n_layers):
                cap = self.capacities[l_idx]
                self.resident[l_idx, :cap] = True
                self._freq[l_idx, :cap] = 1.0

    def access_batch(
        self,
        layer_idx: int,
        batch_expert_union: Iterable[int],
        step: int,
    ) -> Tuple[int, int, int]:
        """Process micro-batch accesses under standard decaying LFU (always-admit)."""
        prev = int(self._last_step[layer_idx])
        if step > prev:
            self._freq[layer_idx] *= self.decay ** (step - prev)
            self._last_step[layer_idx] = step

        res_l = self.resident[layer_idx]
        cap = self.capacities[layer_idx]
        unique_exps = sorted({int(e) for e in batch_expert_union if 0 <= int(e) < self.n_experts})
        pinned = set(unique_exps)

        hits = 0
        cold: List[int] = []
        for eid in unique_exps:
            self._freq[layer_idx, eid] += 1.0
            if res_l[eid]:
                hits += 1
            else:
                cold.append(eid)

        admitted = 0
        cur_count = int(np.sum(res_l))
        for eid in cold:
            if cur_count < cap:
                res_l[eid] = True
                cur_count += 1
                admitted += 1
                continue
            evictable = [int(v) for v in np.flatnonzero(res_l) if int(v) not in pinned]
            if not evictable:
                continue
            victim = min(evictable, key=lambda v: (float(self._freq[layer_idx, v]), -v))
            res_l[victim] = False
            res_l[eid] = True
            admitted += 1
        return hits, len(cold), admitted

