"""Affinity batch scheduler with vectorized dense survival matrices and VIP slot guard."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np

from luckyroute._batch_helpers import (
    AffinitySchedulerConfig, BatchSelectionResult, PendingRequest, SubmodularSlabResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class AffinityBatchScheduler:
    def __init__(self, cfg: AffinitySchedulerConfig) -> None:
        self.cfg = cfg

    def urgency_weight(self, req: PendingRequest) -> float:
        age = max(0, int(req.age))
        excess = max(0, age - int(self.cfg.age_slack))
        return float(self.cfg.base_weight + req.base_priority + self.cfg.age_tie_epsilon * age + self.cfg.alpha_age * (excess ** self.cfg.age_power))

    def _layer_weights(self, n_tracked: int) -> np.ndarray:
        if self.cfg.layer_weights is not None:
            w = np.asarray(self.cfg.layer_weights, dtype=np.float64)
            if w.size == n_tracked:
                return w
        return np.full(n_tracked, 1.0 / max(1, n_tracked), dtype=np.float64)

    def _extract_cold_prob_maps(self, requests: Sequence[PendingRequest], resident_masks: np.ndarray, current_step: Optional[int] = None):
        if not requests:
            return [], np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        res = np.asarray(resident_masks, dtype=np.bool_)
        n_tracked = requests[0].profile.n_tracked
        omega = self._layer_weights(n_tracked)
        cold_maps: List[List[Dict[int, float]]] = []
        single_costs = np.zeros(len(requests), dtype=np.float64)
        for i, req in enumerate(requests):
            prof = req.profile
            if prof.total_updates == 0:
                cold_maps.append([{} for _ in range(n_tracked)])
                single_costs[i] = float(self.cfg.cold_start_prior_cost * np.sum(omega) * prof.cfg.topk)
                continue
            per_slot: List[Dict[int, float]] = []
            cost_i = 0.0
            for slot, l_idx in enumerate(prof.tracked_layers):
                rmask_l = res[l_idx]
                cmap = {eid: prob for eid, prob in prof.activation_probs_for_slot(slot, current_step=current_step).items() if not rmask_l[eid]}
                per_slot.append(cmap)
                cost_i += float(omega[slot]) * sum(cmap.values())
            cold_maps.append(per_slot)
            single_costs[i] = cost_i
        return cold_maps, single_costs, omega

    def _build_dense_survival_tensor(self, requests: Sequence[PendingRequest], cold_maps, omega: np.ndarray):
        n_req, n_tracked = len(requests), omega.size
        unprof = np.array([r.profile.total_updates == 0 for r in requests], dtype=bool)
        expert_ids: List[Dict[int, int]] = []
        slot_omegas: List[float] = []
        slot_probs: List[np.ndarray] = []
        for slot in range(n_tracked):
            w_l = float(omega[slot])
            if w_l == 0.0:
                continue
            eids = sorted({eid for i in range(n_req) if not unprof[i] for eid in cold_maps[i][slot]})
            if not eids:
                continue
            emap = {eid: j for j, eid in enumerate(eids)}
            mat = np.zeros((n_req, len(eids)), dtype=np.float64)
            for i in range(n_req):
                if unprof[i]:
                    continue
                for eid, p in cold_maps[i][slot].items():
                    mat[i, emap[eid]] = p
            expert_ids.append(emap)
            slot_omegas.append(w_l)
            slot_probs.append(mat)
        return unprof, slot_omegas, slot_probs

    def _eval_dense_phi(self, indices: Sequence[int], single_costs: np.ndarray, unprof: np.ndarray, slot_omegas, slot_probs) -> float:
        if not indices:
            return 0.0
        idx_arr = np.asarray(indices, dtype=np.int64)
        total = float(np.sum(single_costs[idx_arr[unprof[idx_arr]]]))
        prof_idx = idx_arr[~unprof[idx_arr]]
        if prof_idx.size == 0:
            return total
        for w_l, mat in zip(slot_omegas, slot_probs):
            surv = np.prod(1.0 - mat[prof_idx], axis=0)
            total += w_l * float(np.sum(1.0 - surv))
        return total

    def expected_cold_union(self, requests: Sequence[PendingRequest], resident_masks: np.ndarray, current_step: Optional[int] = None) -> float:
        if not requests:
            return 0.0
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(requests, resident_masks, current_step=current_step)
        unprof, slot_omegas, slot_probs = self._build_dense_survival_tensor(requests, cold_maps, omega)
        return self._eval_dense_phi(list(range(len(requests))), single_costs, unprof, slot_omegas, slot_probs)

    def theoretical_max_wait_bound(self, n_active_requests: int, max_single_cold_cost: float, batch_budget: Optional[int] = None, max_base_priority_gap: float = 0.0) -> int:
        q = max(1, int(n_active_requests))
        b = max(1, int(self.cfg.batch_budget if batch_budget is None else batch_budget))
        if q <= b:
            return 0
        num = float(self.cfg.lambda_io) * max(0.0, float(max_single_cold_cost)) + max(0.0, float(max_base_priority_gap))
        h_beta = 1 if num <= 0.0 else int(math.floor((num / float(self.cfg.alpha_age)) ** (1.0 / float(self.cfg.age_power)))) + 1
        return int(self.cfg.age_slack) + h_beta + ((q - 1) // b)

    def _greedy_from_seed(self, seed_idx: int, n_req: int, k_target: int, weights: np.ndarray, single_costs: np.ndarray, requests: Sequence[PendingRequest], unprof: np.ndarray, slot_omegas, slot_probs):
        selected = [seed_idx]
        chosen = np.zeros(n_req, dtype=bool)
        chosen[seed_idx] = True
        surv_list = [np.ones(mat.shape[1], dtype=np.float64) for mat in slot_probs]
        if not unprof[seed_idx]:
            for s_i, mat in enumerate(slot_probs):
                surv_list[s_i] *= (1.0 - mat[seed_idx])
        cur_phi, cur_w, lam = float(single_costs[seed_idx]), float(weights[seed_idx]), float(self.cfg.lambda_io)
        ages = np.array([r.age for r in requests], dtype=np.int64)
        while len(selected) < k_target:
            dphi = np.where(unprof, single_costs, 0.0)
            for w_l, mat, surv in zip(slot_omegas, slot_probs, surv_list):
                if not unprof.all():
                    dphi += w_l * (mat @ surv)
            gains = weights - lam * dphi
            gains = np.where(chosen, -math.inf, gains)
            best_gain = float(np.max(gains))
            cands = np.flatnonzero(np.isclose(gains, best_gain, atol=1e-12, rtol=0.0))
            best_idx = int(cands[int(np.argmax(ages[cands]))]) if cands.size else -1
            if best_idx < 0 or (not self.cfg.min_batch_fill and best_gain < 0.0):
                break
            selected.append(best_idx)
            chosen[best_idx] = True
            cur_w += float(weights[best_idx])
            cur_phi += float(dphi[best_idx])
            if not unprof[best_idx]:
                for s_i, mat in enumerate(slot_probs):
                    surv_list[s_i] *= (1.0 - mat[best_idx])
        return selected, cur_w - lam * cur_phi, cur_phi

    def select_batch(self, requests: Sequence[PendingRequest], resident_masks: np.ndarray, batch_budget: Optional[int] = None, current_step: Optional[int] = None) -> BatchSelectionResult:
        n_req = len(requests)
        b_max = int(self.cfg.batch_budget if batch_budget is None else batch_budget)
        if n_req == 0 or b_max <= 0:
            return BatchSelectionResult((), (), 0.0, 0.0, 0.0, 0.0, 0, 0)
        k_target = min(n_req, b_max)
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(requests, resident_masks, current_step=current_step)
        unprof, slot_omegas, slot_probs = self._build_dense_survival_tensor(requests, cold_maps, omega)
        weights = np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        prio_vals = np.array([float(r.base_priority) for r in requests], dtype=np.float64)
        w_max_bound = self.theoretical_max_wait_bound(n_req, float(np.max(single_costs)), b_max, float(np.max(prio_vals) - np.min(prio_vals)))
        max_q_age = max(int(r.age) for r in requests)
        lam = float(self.cfg.lambda_io)
        if k_target == n_req:
            sel = list(range(n_req))
            phi = self._eval_dense_phi(sel, single_costs, unprof, slot_omegas, slot_probs)
            disjoint = float(np.sum(single_costs))
            return BatchSelectionResult(tuple(sel), tuple(r.request_id for r in requests), float(np.sum(weights)) - lam * phi, phi, disjoint, max(0.0, disjoint - phi), max_q_age, w_max_bound)
        single_obj = weights - lam * single_costs
        oldest_idx = int(max(range(n_req), key=lambda i: (requests[i].age, single_obj[i], -i)))
        seeds = [oldest_idx] + [i for i in sorted(range(n_req), key=lambda i: (-single_obj[i], -requests[i].age, i)) if i != oldest_idx][: self.cfg.max_seeds - 1]
        best_sel, best_obj, best_phi = [], -math.inf, 0.0
        for s_idx in seeds:
            sel, obj, phi = self._greedy_from_seed(s_idx, n_req, k_target, weights, single_costs, requests, unprof, slot_omegas, slot_probs)
            if obj > best_obj + 1e-12:
                best_sel, best_obj, best_phi = sel, obj, phi
        if self.cfg.enable_swap_polish and len(best_sel) == k_target and n_req > k_target:
            improved, iters = True, 0
            while improved and iters < 2 * k_target:
                improved, iters = False, iters + 1
                sel_set = set(best_sel)
                unselected = sorted([i for i in range(n_req) if i not in sel_set], key=lambda i: (-weights[i], single_costs[i]))[:8]
                for cand in unselected:
                    for pos in range(len(best_sel)):
                        trial = list(best_sel)
                        trial[pos] = cand
                        t_phi = self._eval_dense_phi(trial, single_costs, unprof, slot_omegas, slot_probs)
                        t_obj = float(np.sum(weights[trial])) - lam * t_phi
                        if t_obj > best_obj + 1e-11:
                            best_sel, best_obj, best_phi, improved = trial, t_obj, t_phi, True
                            break
                    if improved:
                        break
        best_sel = sorted(best_sel, key=lambda i: (-requests[i].age, i))
        disjoint = float(np.sum(single_costs[best_sel]))
        return BatchSelectionResult(tuple(best_sel), tuple(requests[i].request_id for i in best_sel), best_obj, best_phi, disjoint, max(0.0, disjoint - best_phi), max_q_age, w_max_bound)

    def select_fcfs_batch(self, requests: Sequence[PendingRequest], resident_masks: np.ndarray, batch_budget: Optional[int] = None, current_step: Optional[int] = None) -> BatchSelectionResult:
        n_req = len(requests)
        b_max = int(self.cfg.batch_budget if batch_budget is None else batch_budget)
        if n_req == 0 or b_max <= 0:
            return BatchSelectionResult((), (), 0.0, 0.0, 0.0, 0.0, 0, 0)
        k_target = min(n_req, b_max)
        sel = sorted(range(n_req), key=lambda i: (-requests[i].age, requests[i].arrival_step, i))[:k_target]
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(requests, resident_masks, current_step=current_step)
        unprof, slot_omegas, slot_probs = self._build_dense_survival_tensor(requests, cold_maps, omega)
        phi = self._eval_dense_phi(sel, single_costs, unprof, slot_omegas, slot_probs)
        disjoint = float(np.sum(single_costs[sel]))
        weights = np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        return BatchSelectionResult(tuple(sel), tuple(requests[i].request_id for i in sel), float(np.sum(weights[sel])) - float(self.cfg.lambda_io) * phi, phi, disjoint, max(0.0, disjoint - phi), max(int(r.age) for r in requests), (n_req - 1) // b_max)

    def solve_submodular_slab_coverage(self, requests: Sequence[PendingRequest], resident_masks: np.ndarray, slab_budget: int, concave_alpha: float = 2.0, current_step: Optional[int] = None) -> SubmodularSlabResult:
        if not requests or slab_budget <= 0:
            return SubmodularSlabResult((), 0.0, ())
        cold_maps, _, omega = self._extract_cold_prob_maps(requests, resident_masks, current_step=current_step)
        n_req, weights = len(requests), np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        tracked = requests[0].profile.tracked_layers
        inv_index: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        for r_i in range(n_req):
            for slot, l_idx in enumerate(tracked):
                w_l = float(omega[slot])
                if w_l > 0.0:
                    for eid, p in cold_maps[r_i][slot].items():
                        inv_index.setdefault((int(l_idx), int(eid)), []).append((r_i, w_l * p))
        if not inv_index:
            return SubmodularSlabResult((), 0.0, ())
        alpha, req_mass, chosen, gains, used, total_val = float(max(concave_alpha, 1e-6)), np.zeros(n_req, dtype=np.float64), [], [], set(), 0.0
        for _ in range(min(int(slab_budget), len(inv_index))):
            best_key, best_gain = None, -1.0
            for key, postings in inv_index.items():
                if key in used:
                    continue
                g = sum(float(weights[r_i]) * (math.log1p(alpha * (req_mass[r_i] + c)) - math.log1p(alpha * req_mass[r_i])) for r_i, c in postings)
                if g > best_gain + 1e-15 or (abs(g - best_gain) <= 1e-15 and best_key is not None and key < best_key):
                    best_gain, best_key = g, key
            if best_key is None or best_gain <= 0.0:
                break
            used.add(best_key)
            chosen.append(best_key)
            gains.append(best_gain)
            total_val += best_gain
            for r_i, c in inv_index[best_key]:
                req_mass[r_i] += c
        return SubmodularSlabResult(tuple(chosen), total_val, tuple(gains))


@dataclass(frozen=True)
class VIPSlotQuotaConfig:
    n_layers: int
    n_experts: int
    capacities: Tuple[int, ...]
    vip_min_quotas: Tuple[int, ...]
    lrfu_fast_decay: float = 0.85
    lrfu_slow_decay: float = 0.992
    lrfu_fast_weight: float = 0.45
    admission_hysteresis: float = 1.05

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0 or len(self.capacities) != self.n_layers or len(self.vip_min_quotas) != self.n_layers or self.admission_hysteresis < 1.0:
            raise ValueError("Invalid VIPSlotQuotaConfig")
        for cap, vip_q in zip(self.capacities, self.vip_min_quotas):
            if not (0 <= cap <= self.n_experts) or not (0 <= vip_q <= cap):
                raise ValueError("Invalid capacity or vip_min_quota")


@dataclass(frozen=True)
class VIPSlotAccessStats:
    vip_hits: int
    vip_misses: int
    standard_hits: int
    standard_misses: int
    vip_protected_slots: int
    vip_evicted_by_standard: int
    standard_evictions: int
    standard_bypassed: int


VIPSlotQuotaAccessStats = VIPSlotAccessStats


class VIPSlotQuotaGuard:
    def __init__(self, cfg: VIPSlotQuotaConfig, initial_resident_masks: Optional[np.ndarray] = None, initial_vip_masks: Optional[np.ndarray] = None) -> None:
        self.cfg = cfg
        shape = (cfg.n_layers, cfg.n_experts)
        self.resident, self.vip_owned = np.zeros(shape, dtype=np.bool_), np.zeros(shape, dtype=np.bool_)
        self._vip_fast, self._vip_slow = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
        self._std_fast, self._std_slow = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
        self._last_step = np.zeros(cfg.n_layers, dtype=np.int64)
        for l_idx in range(cfg.n_layers):
            cap = cfg.capacities[l_idx]
            chosen = np.flatnonzero(initial_resident_masks[l_idx])[:cap] if initial_resident_masks is not None else np.arange(cap)
            self.resident[l_idx, chosen] = True
            self._std_slow[l_idx, chosen] = 1.0
            if initial_vip_masks is not None:
                v_chosen = np.flatnonzero(np.asarray(initial_vip_masks, dtype=np.bool_)[l_idx] & self.resident[l_idx])[:cap]
                self.vip_owned[l_idx, v_chosen] = True
                self._vip_slow[l_idx, v_chosen] = 2.0

    def _decay_layer(self, layer_idx: int, step: int) -> None:
        prev = int(self._last_step[layer_idx])
        if step > prev:
            dt = step - prev
            f_dec, s_dec = self.cfg.lrfu_fast_decay ** dt, self.cfg.lrfu_slow_decay ** dt
            self._vip_fast[layer_idx] *= f_dec; self._vip_slow[layer_idx] *= s_dec
            self._std_fast[layer_idx] *= f_dec; self._std_slow[layer_idx] *= s_dec
            self._last_step[layer_idx] = step

    def _vip_scores(self, layer_idx: int) -> np.ndarray:
        w = self.cfg.lrfu_fast_weight
        return w * self._vip_fast[layer_idx] + (1.0 - w) * self._vip_slow[layer_idx]

    def _std_scores(self, layer_idx: int) -> np.ndarray:
        w = self.cfg.lrfu_fast_weight
        return w * self._std_fast[layer_idx] + (1.0 - w) * self._std_slow[layer_idx]

    def protected_vip_experts(self, layer_idx: int) -> Set[int]:
        quota = int(self.cfg.vip_min_quotas[layer_idx])
        if quota <= 0:
            return set()
        vip_res = np.flatnonzero(self.resident[layer_idx] & self.vip_owned[layer_idx])
        if vip_res.size <= quota:
            return {int(e) for e in vip_res}
        vscores = self._vip_scores(layer_idx)
        return set(sorted((int(e) for e in vip_res), key=lambda e: (-float(vscores[e]), e))[:quota])

    def vip_resident_count(self, layer_idx: int) -> int:
        return int(np.sum(self.resident[layer_idx] & self.vip_owned[layer_idx]))

    def access_batch(self, layer_idx: int, vip_experts: Iterable[int], standard_experts: Iterable[int], step: int) -> VIPSlotAccessStats:
        self._decay_layer(layer_idx, step)
        res_l, vip_l = self.resident[layer_idx], self.vip_owned[layer_idx]
        cap, vip_quota = int(self.cfg.capacities[layer_idx]), int(self.cfg.vip_min_quotas[layer_idx])
        vip_uniq = sorted({int(e) for e in vip_experts if 0 <= int(e) < self.cfg.n_experts})
        std_uniq = sorted({int(e) for e in standard_experts if 0 <= int(e) < self.cfg.n_experts})
        pinned = set(vip_uniq) | set(std_uniq)
        vip_hits, vip_cold = 0, []
        for eid in vip_uniq:
            self._vip_fast[layer_idx, eid] += 1.0; self._vip_slow[layer_idx, eid] += 1.0
            if res_l[eid]: vip_hits += 1; vip_l[eid] = True
            else: vip_cold.append(eid)
        std_hits, std_cold = 0, []
        for eid in std_uniq:
            self._std_fast[layer_idx, eid] += 1.0; self._std_slow[layer_idx, eid] += 1.0
            if res_l[eid]: std_hits += 1
            elif eid not in vip_uniq: std_cold.append(eid)
        if cap == 0:
            return VIPSlotAccessStats(vip_hits, len(vip_cold), std_hits, len(std_cold), 0, 0, 0, len(std_cold))
        vscores, sscores, cur_count = self._vip_scores(layer_idx), self._std_scores(layer_idx), int(np.sum(res_l))
        for eid in sorted(vip_cold, key=lambda e: (-float(vscores[e]), e)):
            if cur_count < cap:
                res_l[eid] = vip_l[eid] = True; cur_count += 1; continue
            nv = [int(v) for v in np.flatnonzero(res_l & (~vip_l)) if int(v) not in pinned]
            vv = [int(v) for v in np.flatnonzero(res_l & vip_l) if int(v) not in pinned]
            if nv or vv:
                victim = min(nv, key=lambda v: (float(sscores[v]), -v)) if nv else min(vv, key=lambda v: (float(vscores[v]), -v))
                res_l[victim] = vip_l[victim] = False; res_l[eid] = vip_l[eid] = True
            elif self.vip_resident_count(layer_idx) < vip_quota:
                any_nv = [int(v) for v in np.flatnonzero(res_l & (~vip_l)) if int(v) not in vip_uniq]
                if any_nv:
                    victim = min(any_nv, key=lambda v: (float(sscores[v]), -v))
                    res_l[victim] = vip_l[victim] = False; res_l[eid] = vip_l[eid] = True
        protected_vip = self.protected_vip_experts(layer_idx)
        std_evictions = std_bypassed = 0
        for eid in sorted(std_cold, key=lambda e: (-float(sscores[e]), e)):
            if cur_count < cap:
                res_l[eid] = True; vip_l[eid] = False; cur_count += 1; continue
            evictable = [int(v) for v in np.flatnonzero(res_l) if int(v) not in pinned and int(v) not in protected_vip]
            if not evictable:
                std_bypassed += 1; continue
            victim = min(evictable, key=lambda v: (1 if vip_l[v] else 0, float(vscores[v] + sscores[v]) if vip_l[v] else float(sscores[v]), -v))
            victim_val = float(vscores[victim] + sscores[victim]) if vip_l[victim] else float(sscores[victim])
            if float(sscores[eid]) >= self.cfg.admission_hysteresis * victim_val:
                res_l[victim] = vip_l[victim] = False; res_l[eid] = True; vip_l[eid] = False; std_evictions += 1
            else:
                std_bypassed += 1
        protected_after = self.protected_vip_experts(layer_idx)
        return VIPSlotAccessStats(vip_hits, len(vip_cold), std_hits, len(std_cold), len(protected_after), len(protected_vip - protected_after), std_evictions, std_bypassed)
