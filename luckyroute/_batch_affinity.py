"""Affinity batch scheduler."""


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

from luckyroute._batch_helpers import (
    AffinitySchedulerConfig, BatchSelectionResult, ExpertProfileConfig,
    PendingRequest, RequestExpertProfile, SubmodularSlabResult,
    _POPCOUNT_LUT, _SPLITMIX_C1, _SPLITMIX_M1, _SPLITMIX_M2, _UINT64_MAX,
    _splitmix64_hash_matrix, bitset_popcount, bool_mask_to_bitset,
)

class AffinityBatchScheduler:
    """Starvation-free submodular marginal-SSD-cost micro-batch scheduler.

    Given active/waiting requests Q and live resident masks R_L, selects micro-batch
    S subseteq Q (|S| <= B_max) maximizing:

        J(S) = sum_{r in S} w_r(age_r) - lambda_io * Phi(S; R),

    where
        w_r(age_r) = base_weight + r.base_priority + alpha_age * (age_r ** age_power),
        Phi(S; R)  = sum_L omega_L * sum_{e not in R_L} (1 - prod_{r in S} (1 - p_{r,L}(e))).

    Key Theoretical Guarantees
    --------------------------
    1. **Monotone Submodularity of Phi(S; R)** (Lemma 1):
       Every cold expert's union probability ``1 - prod_{r in S}(1 - p_{r,L}(e))`` is
       normalized, monotone non-decreasing, and submodular, giving diminishing marginal
       SSD I/O cost as affinity-matched requests join S.
    2. **Deterministic Starvation-Free Wait Bound** (Theorem 2):
       Every active request is guaranteed to wait at most

           W_max = floor(((lambda_io * Delta_max + delta_w0) / alpha_age)^(1 / beta))
                   + 1 + floor((|Q| - 1) / B_max)

       consecutive steps before being scheduled, bounding P99 ITL tail latency.
    """

    def __init__(self, cfg: AffinitySchedulerConfig) -> None:
        self.cfg = cfg

    def urgency_weight(self, req: PendingRequest) -> float:
        """Compute slack-aware starvation-free request urgency weight w_r(age_r)."""
        age = max(0, int(req.age))
        excess = max(0, age - int(self.cfg.age_slack))
        return (
            float(self.cfg.base_weight)
            + float(req.base_priority)
            + float(self.cfg.age_tie_epsilon) * float(age)
            + float(self.cfg.alpha_age) * (float(excess) ** float(self.cfg.age_power))
        )

    def _layer_weights(self, n_tracked: int) -> np.ndarray:
        if self.cfg.layer_weights is not None:
            w = np.asarray(self.cfg.layer_weights, dtype=np.float64)
            if w.size == n_tracked:
                return w
        # Default: average per layer so lambda_io is invariant to n_layers
        return np.full(n_tracked, 1.0 / max(1, n_tracked), dtype=np.float64)

    def _extract_cold_prob_maps(
        self,
        requests: Sequence[PendingRequest],
        resident_masks: np.ndarray,
        current_step: Optional[int] = None,
    ) -> Tuple[List[List[Dict[int, float]]], np.ndarray, np.ndarray]:
        """Extract per-request, per-tracked-layer cold activation probability maps.

        Returns:
            (cold_maps, single_costs, omega) where:
              - cold_maps[i][slot] is dict[cold_expert_id -> p_{i,slot}(e) in (0, 1]]
              - single_costs[i] == Phi({i}; R)
              - omega[slot] is layer weight omega_L
        """
        if not requests:
            return [], np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        res = np.asarray(resident_masks, dtype=np.bool_)
        prof0 = requests[0].profile
        n_tracked = prof0.n_tracked
        omega = self._layer_weights(n_tracked)

        cold_maps: List[List[Dict[int, float]]] = []
        single_costs = np.zeros(len(requests), dtype=np.float64)

        for i, req in enumerate(requests):
            prof = req.profile
            per_slot: List[Dict[int, float]] = []
            cost_i = 0.0
            if prof.total_updates == 0:
                # Unprofiled cold-start request uses uniform prior cold cost
                for _ in range(n_tracked):
                    per_slot.append({})
                cost_i = float(self.cfg.cold_start_prior_cost * np.sum(omega) * prof.cfg.topk)
            else:
                for slot, l_idx in enumerate(prof.tracked_layers):
                    rmask_l = res[l_idx]
                    pmap = prof.activation_probs_for_slot(slot, current_step=current_step)
                    cmap: Dict[int, float] = {}
                    s_l = 0.0
                    for eid, prob in pmap.items():
                        if not rmask_l[eid]:
                            cmap[eid] = prob
                            s_l += prob
                    per_slot.append(cmap)
                    cost_i += float(omega[slot]) * s_l
            cold_maps.append(per_slot)
            single_costs[i] = cost_i
        return cold_maps, single_costs, omega

    def expected_cold_union(
        self,
        requests: Sequence[PendingRequest],
        resident_masks: np.ndarray,
        current_step: Optional[int] = None,
    ) -> float:
        """Evaluate exact monotone submodular expected cold-expert union Phi(S; R)."""
        if not requests:
            return 0.0
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(
            requests, resident_masks, current_step=current_step
        )
        return self._eval_subset_phi(list(range(len(requests))), cold_maps, single_costs, requests, omega)

    def _eval_subset_phi(
        self,
        indices: Sequence[int],
        cold_maps: List[List[Dict[int, float]]],
        single_costs: np.ndarray,
        requests: Sequence[PendingRequest],
        omega: np.ndarray,
    ) -> float:
        if not indices:
            return 0.0
        n_tracked = omega.size
        total = 0.0
        # Unprofiled requests contribute independent prior cold cost
        unprofiled_prior = 0.0
        profiled_idxs: List[int] = []
        for idx in indices:
            if requests[idx].profile.total_updates == 0:
                unprofiled_prior += float(single_costs[idx])
            else:
                profiled_idxs.append(idx)

        for slot in range(n_tracked):
            w_l = float(omega[slot])
            if w_l == 0.0:
                continue
            surv: Dict[int, float] = {}
            for idx in profiled_idxs:
                for eid, p in cold_maps[idx][slot].items():
                    surv[eid] = surv.get(eid, 1.0) * (1.0 - p)
            if surv:
                total += w_l * sum(1.0 - s for s in surv.values())
        return total + unprofiled_prior

    def theoretical_max_wait_bound(
        self,
        n_active_requests: int,
        max_single_cold_cost: float,
        batch_budget: Optional[int] = None,
        max_base_priority_gap: float = 0.0,
    ) -> int:
        """Exact deterministic worst-case wait bound W_max (Theorem 2).

        Guarantees that no active request waits more than W_max consecutive steps
        before being scheduled into a micro-batch.
        """
        q = max(1, int(n_active_requests))
        b = max(1, int(self.cfg.batch_budget if batch_budget is None else batch_budget))
        if q <= b:
            return 0
        numerator = float(self.cfg.lambda_io) * max(0.0, float(max_single_cold_cost)) + max(
            0.0, float(max_base_priority_gap)
        )
        if numerator <= 0.0:
            h_beta = 1
        else:
            ratio = numerator / float(self.cfg.alpha_age)
            h_beta = int(math.floor(ratio ** (1.0 / float(self.cfg.age_power)))) + 1
        return int(self.cfg.age_slack) + h_beta + ((q - 1) // b)

    def _greedy_from_seed(
        self,
        seed_idx: int,
        n_req: int,
        k_target: int,
        weights: np.ndarray,
        cold_maps: List[List[Dict[int, float]]],
        single_costs: np.ndarray,
        requests: Sequence[PendingRequest],
        omega: np.ndarray,
    ) -> Tuple[List[int], float, float]:
        """Run marginal-SSD-cost greedy starting from ``seed_idx``."""
        n_tracked = omega.size
        selected: List[int] = [seed_idx]
        chosen_mask = np.zeros(n_req, dtype=bool)
        chosen_mask[seed_idx] = True

        # Maintain exact survival probabilities prod_{q in S} (1 - p_{q,L}(e))
        surv: List[Dict[int, float]] = [{} for _ in range(n_tracked)]
        if requests[seed_idx].profile.total_updates > 0:
            for slot in range(n_tracked):
                for eid, p in cold_maps[seed_idx][slot].items():
                    surv[slot][eid] = 1.0 - p

        cur_phi = float(single_costs[seed_idx])
        cur_w = float(weights[seed_idx])
        lam = float(self.cfg.lambda_io)

        while len(selected) < k_target:
            best_idx = -1
            best_gain = -math.inf
            best_dphi = 0.0

            for cand in range(n_req):
                if chosen_mask[cand]:
                    continue
                if requests[cand].profile.total_updates == 0:
                    dphi = float(single_costs[cand])
                else:
                    dphi = 0.0
                    c_slots = cold_maps[cand]
                    for slot in range(n_tracked):
                        cmap = c_slots[slot]
                        if not cmap:
                            continue
                        s_slot = surv[slot]
                        add_l = 0.0
                        for eid, p in cmap.items():
                            add_l += p * s_slot.get(eid, 1.0)
                        dphi += float(omega[slot]) * add_l
                gain = float(weights[cand]) - lam * dphi
                if (gain > best_gain + 1e-12) or (
                    abs(gain - best_gain) <= 1e-12
                    and (best_idx < 0 or requests[cand].age > requests[best_idx].age)
                ):
                    best_gain = gain
                    best_idx = cand
                    best_dphi = dphi

            if best_idx < 0:
                break
            if not self.cfg.min_batch_fill and best_gain < 0.0:
                break

            selected.append(best_idx)
            chosen_mask[best_idx] = True
            cur_w += float(weights[best_idx])
            cur_phi += best_dphi
            if requests[best_idx].profile.total_updates > 0:
                for slot in range(n_tracked):
                    s_slot = surv[slot]
                    for eid, p in cold_maps[best_idx][slot].items():
                        s_slot[eid] = s_slot.get(eid, 1.0) * (1.0 - p)

        return selected, cur_w - lam * cur_phi, cur_phi

    def select_batch(
        self,
        requests: Sequence[PendingRequest],
        resident_masks: np.ndarray,
        batch_budget: Optional[int] = None,
        current_step: Optional[int] = None,
    ) -> BatchSelectionResult:
        """Select the optimal affinity-aligned, starvation-free micro-batch S."""
        n_req = len(requests)
        b_max = int(self.cfg.batch_budget if batch_budget is None else batch_budget)
        if n_req == 0 or b_max <= 0:
            return BatchSelectionResult((), (), 0.0, 0.0, 0.0, 0.0, 0, 0)

        k_target = min(n_req, b_max)
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(
            requests, resident_masks, current_step=current_step
        )
        weights = np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        max_single_cost = float(np.max(single_costs)) if single_costs.size > 0 else 0.0
        prio_vals = np.array([float(r.base_priority) for r in requests], dtype=np.float64)
        prio_gap = float(np.max(prio_vals) - np.min(prio_vals)) if prio_vals.size > 0 else 0.0
        w_max_bound = self.theoretical_max_wait_bound(
            n_active_requests=n_req,
            max_single_cold_cost=max_single_cost,
            batch_budget=b_max,
            max_base_priority_gap=prio_gap,
        )
        max_q_age = max(int(r.age) for r in requests)

        if k_target == n_req:
            sel = list(range(n_req))
            phi = self._eval_subset_phi(sel, cold_maps, single_costs, requests, omega)
            disjoint = float(np.sum(single_costs))
            obj = float(np.sum(weights)) - float(self.cfg.lambda_io) * phi
            return BatchSelectionResult(
                selected_indices=tuple(sel),
                selected_ids=tuple(requests[i].request_id for i in sel),
                objective_value=obj,
                expected_cold_union=phi,
                disjoint_cold_sum=disjoint,
                coalesced_cold_savings=max(0.0, disjoint - phi),
                max_queue_age=max_q_age,
                theoretical_w_max=w_max_bound,
            )

        # Build diverse seed set: always include oldest (starvation anchor) + top marginal seeds
        lam = float(self.cfg.lambda_io)
        single_obj = weights - lam * single_costs
        oldest_idx = int(max(range(n_req), key=lambda i: (requests[i].age, single_obj[i], -i)))
        order_obj = sorted(range(n_req), key=lambda i: (-single_obj[i], -requests[i].age, i))
        seeds: List[int] = [oldest_idx]
        for idx in order_obj:
            if len(seeds) >= self.cfg.max_seeds:
                break
            if idx not in seeds:
                seeds.append(idx)

        best_sel: List[int] = []
        best_obj = -math.inf
        best_phi = 0.0

        for s_idx in seeds:
            sel, obj, phi = self._greedy_from_seed(
                seed_idx=s_idx,
                n_req=n_req,
                k_target=k_target,
                weights=weights,
                cold_maps=cold_maps,
                single_costs=single_costs,
                requests=requests,
                omega=omega,
            )
            if obj > best_obj + 1e-12:
                best_sel = sel
                best_obj = obj
                best_phi = phi

        # Optional 1-swap local polish (strictly improves J(S) and enforces Theorem 2 dominance!)
        if self.cfg.enable_swap_polish and len(best_sel) == k_target and n_req > k_target:
            improved = True
            iters = 0
            while improved and iters < 2 * k_target:
                improved = False
                iters += 1
                sel_set = set(best_sel)
                unselected = [i for i in range(n_req) if i not in sel_set]
                # Check candidate swaps prioritizing high-urgency unselected requests
                unselected.sort(key=lambda i: (-weights[i], single_costs[i]))
                for cand in unselected[: min(len(unselected), 8)]:
                    for pos in range(len(best_sel)):
                        trial = list(best_sel)
                        trial[pos] = cand
                        t_phi = self._eval_subset_phi(trial, cold_maps, single_costs, requests, omega)
                        t_obj = float(np.sum(weights[trial])) - lam * t_phi
                        if t_obj > best_obj + 1e-11:
                            best_sel = trial
                            best_obj = t_obj
                            best_phi = t_phi
                            improved = True
                            break
                    if improved:
                        break

        # Deterministic tie-order: sort selected indices by (-age, index)
        best_sel = sorted(best_sel, key=lambda i: (-requests[i].age, i))
        disjoint = float(np.sum(single_costs[best_sel]))
        return BatchSelectionResult(
            selected_indices=tuple(best_sel),
            selected_ids=tuple(requests[i].request_id for i in best_sel),
            objective_value=best_obj,
            expected_cold_union=best_phi,
            disjoint_cold_sum=disjoint,
            coalesced_cold_savings=max(0.0, disjoint - best_phi),
            max_queue_age=max_q_age,
            theoretical_w_max=w_max_bound,
        )

    def select_fcfs_batch(
        self,
        requests: Sequence[PendingRequest],
        resident_masks: np.ndarray,
        batch_budget: Optional[int] = None,
        current_step: Optional[int] = None,
    ) -> BatchSelectionResult:
        """Standard FCFS / oldest-first continuous batching baseline (lambda_io = 0)."""
        n_req = len(requests)
        b_max = int(self.cfg.batch_budget if batch_budget is None else batch_budget)
        if n_req == 0 or b_max <= 0:
            return BatchSelectionResult((), (), 0.0, 0.0, 0.0, 0.0, 0, 0)
        k_target = min(n_req, b_max)
        # Standard continuous-batching FCFS: highest waiting age, tie-break by arrival order
        order = sorted(range(n_req), key=lambda i: (-requests[i].age, requests[i].arrival_step, i))
        sel = order[:k_target]
        cold_maps, single_costs, omega = self._extract_cold_prob_maps(
            requests, resident_masks, current_step=current_step
        )
        phi = self._eval_subset_phi(sel, cold_maps, single_costs, requests, omega)
        disjoint = float(np.sum(single_costs[sel]))
        weights = np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        obj = float(np.sum(weights[sel])) - float(self.cfg.lambda_io) * phi
        return BatchSelectionResult(
            selected_indices=tuple(sel),
            selected_ids=tuple(requests[i].request_id for i in sel),
            objective_value=obj,
            expected_cold_union=phi,
            disjoint_cold_sum=disjoint,
            coalesced_cold_savings=max(0.0, disjoint - phi),
            max_queue_age=max(int(r.age) for r in requests),
            theoretical_w_max=(n_req - 1) // b_max,
        )

    def solve_submodular_slab_coverage(
        self,
        requests: Sequence[PendingRequest],
        resident_masks: np.ndarray,
        slab_budget: int,
        concave_alpha: float = 2.0,
        current_step: Optional[int] = None,
    ) -> SubmodularSlabResult:
        """Exact (1 - 1/e) greedy solver for the dual monotone submodular slab coverage problem.

        Selects a cold-expert working-set slab A subseteq E \\ R of cardinality |A| <= slab_budget
        maximizing the normalized, monotone non-decreasing, submodular multi-tenant coverage
        objective (Nemhauser-Wolsey-Fisher 1978):

            F_cov(A) = sum_{r in Q} w_r(age_r) * log(1 + concave_alpha * sum_{(L,e) in A} omega_L * p_{r,L}(e)).

        Because psi(u) = log(1 + alpha * u) is strictly concave and non-decreasing with psi(0) = 0,
        F_cov(A) is monotone submodular, so greedy selection is guaranteed to satisfy

            F_cov(A_greedy) >= (1 - 1/e) * max_{|A| <= slab_budget} F_cov(A).
        """
        if not requests or slab_budget <= 0:
            return SubmodularSlabResult((), 0.0, ())

        cold_maps, _, omega = self._extract_cold_prob_maps(
            requests, resident_masks, current_step=current_step
        )
        n_req = len(requests)
        weights = np.array([self.urgency_weight(r) for r in requests], dtype=np.float64)
        tracked = requests[0].profile.tracked_layers

        # Build inverted index: (layer_idx, expert_id) -> list[(req_idx, omega_L * p)]
        inv_index: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        for r_i in range(n_req):
            for slot, l_idx in enumerate(tracked):
                w_l = float(omega[slot])
                if w_l <= 0.0:
                    continue
                for eid, p in cold_maps[r_i][slot].items():
                    key = (int(l_idx), int(eid))
                    inv_index.setdefault(key, []).append((r_i, w_l * p))

        if not inv_index:
            return SubmodularSlabResult((), 0.0, ())

        alpha = float(max(concave_alpha, 1e-6))
        req_mass = np.zeros(n_req, dtype=np.float64)
        chosen: List[Tuple[int, int]] = []
        gains: List[float] = []
        used: Set[Tuple[int, int]] = set()
        total_val = 0.0

        k_lim = min(int(slab_budget), len(inv_index))
        for _ in range(k_lim):
            best_key: Optional[Tuple[int, int]] = None
            best_gain = -1.0
            for key, postings in inv_index.items():
                if key in used:
                    continue
                g = 0.0
                for r_i, contrib in postings:
                    old_u = req_mass[r_i]
                    g += float(weights[r_i]) * (
                        math.log1p(alpha * (old_u + contrib)) - math.log1p(alpha * old_u)
                    )
                if g > best_gain + 1e-15 or (
                    abs(g - best_gain) <= 1e-15 and best_key is not None and key < best_key
                ):
                    best_gain = g
                    best_key = key
            if best_key is None or best_gain <= 0.0:
                break
            used.add(best_key)
            chosen.append(best_key)
            gains.append(best_gain)
            total_val += best_gain
            for r_i, contrib in inv_index[best_key]:
                req_mass[r_i] += contrib

        return SubmodularSlabResult(
            selected_experts=tuple(chosen),
            coverage_value=total_val,
            marginal_gains=tuple(gains),
        )

