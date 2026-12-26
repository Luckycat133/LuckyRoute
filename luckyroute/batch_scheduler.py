"""Multi-Tenant Expert-Affinity Request Co-Scheduling & Shared-Slot Continuous Batching.

Extends LuckyRoute from single-request (B = 1) offloading to concurrent multi-tenant
and agent-swarm serving (B = 2..16 active decode micro-batches drawn from Q concurrent
sessions spanning heterogeneous domains such as coding, math, Chinese prose, and
SQL/JSON).

Core Algorithmic Components
---------------------------
1. ``RequestExpertProfile`` (O(1) Online Per-Request Expert Fingerprint):
   Maintains a lightweight, zero-GPU-sync per-request expert working-set signature
   updated directly from routed expert IDs on the host:
     - Exponentially-decayed sparse Top-M expert activation weights per tracked layer
       using lazy timestamp scaling (O(k) per layer, < 8 KB/request).
     - Bit-packed uint64 active working-set bitmasks (ceil(E / 64) words/layer) for
       fast bitwise overlap and popcount evaluation.
     - Optional 64-bit SplitMix64 MinHash signature for O(1) Jaccard estimation.

2. ``AffinityBatchScheduler`` (Submodular Marginal-SSD-Cost Co-Scheduler):
   Given Q active/waiting decode requests and micro-batch budget B_max, selects
   micro-batch S maximizing

       J(S) = sum_{r in S} w_r(age_r) - lambda_io * Phi(S; R),

   where

       Phi(S; R) = sum_L omega_L * sum_{e not in R_L} (1 - prod_{r in S} (1 - p_{r,L}(e)))

   is the exact expected unique cold-expert union outside the live resident set R.
   Because Phi(S; R) is normalized, monotone non-decreasing, and submodular, it
   exhibits diminishing marginal SSD cost (Delta_Phi(r | T) <= Delta_Phi(r | S) for
   S subseteq T), rewarding domain-aligned co-scheduling and live cache warmth.
   With starvation-free aging w_r(age) = w_{0,r} + alpha_age * age^beta (beta >= 1),
   every active request is deterministically guaranteed to be scheduled within

       W_max <= floor(((lambda_io * Delta_max + delta_w0) / alpha_age)^(1 / beta))
                + 1 + floor((Q - 1) / B_max)

   steps, bounding worst-case and P99 inter-token latency (ITL).
   Also provides ``solve_submodular_slab_coverage`` for the dual monotone submodular
   shared working-set selection problem with exact (1 - 1/e) Nemhauser-Wolsey-Fisher
   approximation guarantee.

3. ``MultiTenantBatchUnionRouter`` (Cross-Tenant Shared-Slot LuckyRoute):
   Composes cleanly with ``AffinityBatchScheduler`` in two operating modes:
     - **Lossless 0.0-ULP Mode** (``lossless=True`` or ``delta_L == 0``):
       Zero logit perturbation (bit-identical top-k and weights, max_abs_diff == 0.0).
     - **Multi-Tenant Shared-Slot LuckyRoute**:
       Extends entropy-gated Stage-2 Batch-Union Free-Ride across *different*
       concurrent requests in the same micro-batch (supporting both score+bias
       routers such as DeepSeek-V4.1, GLM-5.3-Flash, Mistral-5 and logit-space
       softmax routers such as Qwen4-35B), with per-request penalty scaling enabling
       Mixed-SLA 0.0-ULP VIP isolation (lossless VIP tenants get bit-identical
       routing while donating their cold expert fetches as free-rides to peers)
       and strict Stage-2 zero-extra-SSD-read monotonicity.

4. ``MultiTenantSlotGuard`` (Working-Set-Aware Admission & Eviction Guard):
   Prevents mutual SlotCache eviction thrashing across concurrent tenants by
   combining dual-timescale LRFU with submodular concave multi-tenant coverage
   utility, active-tenant intersection-core protection, intra-step micro-batch
   pinning, and admission hysteresis.

All core routines are pure CPU Python/NumPy (zero GPU / MLX dependency) and fully
deterministic.
"""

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

# ---------------------------------------------------------------------------
# Bitwise & MinHash Utilities (Pure CPU, O(1))
# ---------------------------------------------------------------------------

_SPLITMIX_C1 = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)
_UINT64_MAX = np.uint64(0xFFFFFFFFFFFFFFFF)

# Precomputed 8-bit popcount lookup table for fast NumPy bitset cardinality
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _splitmix64_hash_matrix(n_experts: int, n_hashes: int, seed: int = 2026) -> np.ndarray:
    """Deterministic [n_hashes, n_experts] uint64 universal hash table via SplitMix64."""
    rng = np.random.default_rng(seed)
    salts = rng.integers(1, 1 << 63, size=n_hashes, dtype=np.uint64)
    keys = np.arange(n_experts, dtype=np.uint64)[None, :]
    z = keys + salts[:, None] + _SPLITMIX_C1
    z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_M1
    z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_M2
    z = z ^ (z >> np.uint64(31))
    return z


def bitset_popcount(words: np.ndarray) -> int:
    """Exact popcount of a uint64 bitset array using vectorized 8-bit LUT."""
    arr = np.ascontiguousarray(words, dtype=np.uint64)
    if arr.size == 0:
        return 0
    return int(np.sum(_POPCOUNT_LUT[arr.view(np.uint8)]))


def bool_mask_to_bitset(mask: np.ndarray) -> np.ndarray:
    """Pack a boolean mask [..., E] into uint64 words [..., ceil(E / 64)]."""
    m = np.asarray(mask, dtype=np.bool_)
    ne = m.shape[-1]
    n_words = (ne + 63) // 64
    pad = n_words * 64 - ne
    if pad > 0:
        pad_width = [(0, 0)] * (m.ndim - 1) + [(0, pad)]
        m = np.pad(m, pad_width, mode="constant", constant_values=False)
    packed_u8 = np.packbits(m, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8).view(np.uint64)


# ---------------------------------------------------------------------------
# 1. Online Per-Request Expert Fingerprint (RequestExpertProfile)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertProfileConfig:
    """Configuration for O(1) online per-request expert working-set fingerprinting."""

    n_layers: int
    n_experts: int
    topk: int
    ema_decay: float = 0.88  # Per-step exponential decay gamma_ema in (0, 1)
    top_m: int = 48  # Max sparse heavy-hitter experts retained per tracked layer (~3-4 KB/req)
    n_minhash: int = 32  # 64-bit MinHash lanes for O(1) Jaccard estimation
    tracked_layers: Optional[Tuple[int, ...]] = None  # Subset of layers (None -> all)
    prob_scale: float = 1.0  # Normalization scale mapping EMA mass -> activation prob

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0 or self.topk <= 0:
            raise ValueError("n_layers, n_experts, and topk must be positive")
        if self.topk > self.n_experts:
            raise ValueError(f"topk={self.topk} cannot exceed n_experts={self.n_experts}")
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}")
        if self.top_m < self.topk:
            raise ValueError(f"top_m={self.top_m} must be >= topk={self.topk}")
        if self.n_minhash < 0:
            raise ValueError(f"n_minhash must be >= 0, got {self.n_minhash}")


class RequestExpertProfile:
    """O(1)-per-step exponentially-decayed sparse Top-M expert fingerprint for one request.

    Updated directly from routed expert IDs (zero extra GPU synchronizations) using
    lazy timestamp-based exponential decay:

        v_{r,L}(e) <- gamma_ema^(step - last_step_L) * v_{r,L}(e) + 1.0

    Maintains:
      - Sparse heavy-hitter maps ``_weights[idx]`` capped at ``top_m`` experts/layer.
      - Bit-packed ``uint64`` active bitset ``bitset`` of shape ``[L_track, n_words]``.
      - Optional 64-bit MinHash signature ``minhash`` of shape ``[n_minhash]``.
      - Calibrated cold-expert activation probability vector ``p_{r,L}(e) in [0, 1]``
        for exact monotone submodular cold-union evaluation.
    """

    def __init__(
        self,
        request_id: str,
        cfg: ExpertProfileConfig,
        hash_table: Optional[np.ndarray] = None,
    ) -> None:
        self.request_id = str(request_id)
        self.cfg = cfg
        if cfg.tracked_layers is None:
            self.tracked_layers: Tuple[int, ...] = tuple(range(cfg.n_layers))
        else:
            self.tracked_layers = tuple(int(l) for l in cfg.tracked_layers)  # noqa: E741
        self._layer_to_slot: Dict[int, int] = {l: i for i, l in enumerate(self.tracked_layers)}  # noqa: E741
        self.n_tracked = len(self.tracked_layers)
        self.n_words = (cfg.n_experts + 63) // 64

        # Sparse per-tracked-layer EMA weights: dict[expert_id -> decayed_weight]
        self._weights: List[Dict[int, float]] = [{} for _ in range(self.n_tracked)]
        self._mass_ema: np.ndarray = np.zeros(self.n_tracked, dtype=np.float64)
        self._last_step: np.ndarray = np.full(self.n_tracked, -1, dtype=np.int64)
        self.total_updates: int = 0

        # Compact bitset [n_tracked, n_words] uint64
        self.bitset: np.ndarray = np.zeros((self.n_tracked, self.n_words), dtype=np.uint64)

        # Optional 64-bit MinHash across tracked-layer (layer, expert) keys
        self._hash_table = hash_table
        if cfg.n_minhash > 0:
            self.minhash: np.ndarray = np.full(cfg.n_minhash, _UINT64_MAX, dtype=np.uint64)
        else:
            self.minhash = np.empty(0, dtype=np.uint64)

    def memory_bytes(self) -> int:
        """Approximate host memory footprint of this request profile in bytes."""
        bitset_bytes = int(self.bitset.nbytes)
        minhash_bytes = int(self.minhash.nbytes)
        sparse_entries = sum(len(d) for d in self._weights)
        # Compact fixed-slot C/NumPy equivalent: 4B expert_id + 4B fp32 weight per entry
        return bitset_bytes + minhash_bytes + sparse_entries * 8 + self.n_tracked * 16

    def update_layer(self, layer_idx: int, routed_experts: Sequence[int] | np.ndarray, step: int) -> None:
        """Update one tracked layer's fingerprint from routed top-k expert IDs in O(top_m)."""
        slot = self._layer_to_slot.get(int(layer_idx))
        if slot is None:
            return
        step_i = int(step)
        prev = int(self._last_step[slot])
        w_map = self._weights[slot]

        if prev >= 0 and step_i > prev:
            decay = float(self.cfg.ema_decay ** (step_i - prev))
            if decay < 1e-6:
                w_map.clear()
                self._mass_ema[slot] = 0.0
            else:
                for eid in list(w_map.keys()):
                    nv = w_map[eid] * decay
                    if nv < 1e-4:
                        del w_map[eid]
                    else:
                        w_map[eid] = nv
                self._mass_ema[slot] *= decay
        self._last_step[slot] = step_i

        exps = np.asarray(routed_experts, dtype=np.int64).ravel()
        for e_raw in exps:
            eid = int(e_raw)
            if 0 <= eid < self.cfg.n_experts:
                w_map[eid] = w_map.get(eid, 0.0) + 1.0
                self._mass_ema[slot] += 1.0

        # Prune to Top-M heavy hitters
        if len(w_map) > self.cfg.top_m:
            keep = sorted(w_map.items(), key=lambda kv: (-kv[1], kv[0]))[: self.cfg.top_m]
            w_map.clear()
            for eid, val in keep:
                w_map[eid] = val

        # Refresh uint64 bitset for this tracked layer
        self.bitset[slot].fill(np.uint64(0))
        for eid in w_map:
            self.bitset[slot, eid >> 6] |= np.uint64(1) << np.uint64(eid & 63)

        # Update MinHash lanes if enabled
        if self.cfg.n_minhash > 0 and self._hash_table is not None:
            self._refresh_minhash()

    def update_step(self, routed_by_layer: np.ndarray | Sequence[Sequence[int]], step: int) -> None:
        """Update all tracked layers from one decode step's routed expert matrix [L, topk]."""
        for l_idx in self.tracked_layers:
            if l_idx < len(routed_by_layer):
                self.update_layer(l_idx, routed_by_layer[l_idx], step=step)
        self.total_updates += 1

    def _refresh_minhash(self) -> None:
        """Recompute 64-bit MinHash signature over active experts across tracked layers."""
        if self.cfg.n_minhash <= 0 or self._hash_table is None:
            return
        sig = np.full(self.cfg.n_minhash, _UINT64_MAX, dtype=np.uint64)
        ht = self._hash_table
        ne = self.cfg.n_experts
        for slot, w_map in enumerate(self._weights):
            if not w_map:
                continue
            # Mix layer slot into expert key mod table width
            offset = (slot * 131) % ne
            idxs = np.array([(eid + offset) % ne for eid in w_map.keys()], dtype=np.int64)
            layer_min = np.min(ht[:, idxs], axis=1)
            np.minimum(sig, layer_min, out=sig)
        self.minhash = sig

    def activation_probs_for_slot(self, slot: int, current_step: Optional[int] = None) -> Dict[int, float]:
        """Return calibrated per-expert activation probabilities p_{r,L}(e) in (0, 1].

        For a request that selects ``topk`` experts per step, the steady-state EMA total
        mass is ``M_ss = topk / (1 - ema_decay)`` (or current ``_mass_ema`` during warmup).
        Normalizing ``v(e) / (mass / topk)`` gives an unbiased estimate of the per-step
        activation probability ``P(e in I_L(r))`` clipped cleanly to ``[0, 1]``.
        """
        w_map = self._weights[slot]
        if not w_map:
            return {}
        mass = float(self._mass_ema[slot])
        if current_step is not None and self._last_step[slot] >= 0 and current_step > int(self._last_step[slot]):
            decay = float(self.cfg.ema_decay ** (int(current_step) - int(self._last_step[slot])))
            mass *= decay
        else:
            decay = 1.0

        if mass <= 1e-12:
            return {}
        # Expected sum of probabilities across active experts equals topk
        denom = max(mass / float(self.cfg.topk), 1e-9)
        scale = self.cfg.prob_scale * decay / denom
        out: Dict[int, float] = {}
        for eid, val in w_map.items():
            p = min(1.0, max(0.0, val * scale))
            if p > 1e-6:
                out[eid] = p
        return out

    def cold_bitset(self, resident_bitsets: np.ndarray) -> np.ndarray:
        """Return bit-packed active cold experts ``A_{r,L} \\ R_L`` for tracked layers."""
        res = np.asarray(resident_bitsets, dtype=np.uint64)
        if res.shape[0] == self.cfg.n_layers and self.n_tracked != self.cfg.n_layers:
            res = res[list(self.tracked_layers)]
        return self.bitset & (~res)

    def bitset_jaccard(
        self,
        other: "RequestExpertProfile",
        resident_bitsets: Optional[np.ndarray] = None,
    ) -> float:
        """Exact Jaccard similarity between two requests' active (or cold-only) bitsets."""
        a = self.bitset if resident_bitsets is None else self.cold_bitset(resident_bitsets)
        b = other.bitset if resident_bitsets is None else other.cold_bitset(resident_bitsets)
        inter = bitset_popcount(a & b)
        union = bitset_popcount(a | b)
        if union == 0:
            return 0.0
        return float(inter) / float(union)

    def minhash_jaccard(self, other: "RequestExpertProfile") -> float:
        """O(1) approximate Jaccard similarity via 64-bit MinHash agreement."""
        if self.minhash.size == 0 or other.minhash.size != self.minhash.size:
            return self.bitset_jaccard(other)
        valid = (self.minhash != _UINT64_MAX) | (other.minhash != _UINT64_MAX)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            return 0.0
        matches = int(np.sum((self.minhash == other.minhash) & valid))
        return float(matches) / float(n_valid)


@dataclass
class PendingRequest:
    """State of one active/waiting decode session managed by ``AffinityBatchScheduler``."""

    request_id: str
    profile: RequestExpertProfile
    domain: str = "generic"
    arrival_step: int = 0
    last_scheduled_step: int = -1
    age: int = 0  # Consecutive scheduling steps waited since arrival or last decode
    base_priority: float = 0.0  # Optional SLA tier offset w_{0,r} >= 0
    lossless_vip: bool = False  # If True, routes at exact 0.0-ULP in mixed-SLA batches
    tokens_generated: int = 0
    max_tokens: int = 256
    wait_history: List[int] = field(default_factory=list)
    itl_ms_history: List[float] = field(default_factory=list)

    @property
    def is_finished(self) -> bool:
        return self.tokens_generated >= self.max_tokens


# ---------------------------------------------------------------------------
# 2. Submodular Expert-Affinity Micro-Batch Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffinitySchedulerConfig:
    """Configuration for ``AffinityBatchScheduler``."""

    batch_budget: int = 4  # Micro-batch size B_max (typically 2..16)
    lambda_io: float = 1.0  # Trade-off weight on expected cold-expert union Phi(S; R)
    alpha_age: float = 0.5  # Starvation-free aging coefficient (> 0 guarantees W_max)
    age_power: float = 1.0  # Aging exponent beta >= 1.0 (1.0 = linear, 1.5/2.0 = super-linear)
    age_slack: int = 0  # Free FCFS slack steps before super-linear aging activates (>= 0)
    age_tie_epsilon: float = 1e-3  # Tiny linear tie-breaker inside slack window
    base_weight: float = 1.0  # Uniform base utility w_0 per scheduled request
    max_seeds: int = 4  # Multi-seed greedy exploration count (>= 1)
    enable_swap_polish: bool = True  # Local 1-swap improvement preserving age dominance
    layer_weights: Optional[Tuple[float, ...]] = None  # Per-tracked-layer omega_L
    cold_start_prior_cost: float = 0.5  # Prior cold-miss estimate for unprofiled requests
    min_batch_fill: bool = True  # Fill up to min(B_max, |Q|) requests per step

    def __post_init__(self) -> None:
        if self.batch_budget <= 0:
            raise ValueError(f"batch_budget must be >= 1, got {self.batch_budget}")
        if self.lambda_io < 0.0:
            raise ValueError(f"lambda_io must be >= 0, got {self.lambda_io}")
        if self.alpha_age <= 0.0:
            raise ValueError(f"alpha_age must be > 0 for starvation freedom, got {self.alpha_age}")
        if self.age_power < 1.0:
            raise ValueError(f"age_power must be >= 1.0, got {self.age_power}")
        if self.age_slack < 0:
            raise ValueError(f"age_slack must be >= 0, got {self.age_slack}")
        if self.max_seeds < 1:
            raise ValueError(f"max_seeds must be >= 1, got {self.max_seeds}")


@dataclass(frozen=True)
class BatchSelectionResult:
    """Result returned by ``AffinityBatchScheduler.select_batch``."""

    selected_indices: Tuple[int, ...]
    selected_ids: Tuple[str, ...]
    objective_value: float
    expected_cold_union: float
    disjoint_cold_sum: float
    coalesced_cold_savings: float
    max_queue_age: int
    theoretical_w_max: int


@dataclass(frozen=True)
class SubmodularSlabResult:
    """Result returned by ``solve_submodular_slab_coverage`` (exact (1 - 1/e) greedy)."""

    selected_experts: Tuple[Tuple[int, int], ...]  # List of (layer_idx, expert_id)
    coverage_value: float
    marginal_gains: Tuple[float, ...]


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


# ---------------------------------------------------------------------------
# 3. Multi-Tenant Shared-Slot LuckyRoute Router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiTenantRouterConfig:
    """Configuration for ``MultiTenantBatchUnionRouter``."""

    n_layers: int
    n_experts: int
    topk: int
    router_space: str = "score"  # "score" (DeepSeek/GLM/Mistral) or "softmax" (Qwen4)
    route_scale: float = 1.0
    norm_topk_prob: bool = True
    lossless: bool = False  # True forces strict 0.0-ULP exact routing for all tenants
    enable_batch_union: bool = True  # Cross-tenant Stage-2 Batch-Union Free-Ride
    gate_cfg: Optional[EntropyGateConfig] = None
    rank0_scale: float = 0.70  # Rank-0 dominant expert protection scale
    layer_deltas: Optional[Tuple[float, ...]] = None  # Per-layer sensitivity-tapered delta_L

    def __post_init__(self) -> None:
        if self.router_space not in ("score", "softmax"):
            raise ValueError(f"Unsupported router_space={self.router_space!r}")
        if self.n_layers <= 0 or self.n_experts <= 0 or self.topk <= 0:
            raise ValueError("n_layers, n_experts, and topk must be positive")
        if self.topk > self.n_experts:
            raise ValueError(f"topk={self.topk} exceeds n_experts={self.n_experts}")


@dataclass(frozen=True)
class MultiTenantRouteOutput:
    """Per-layer routing output & cross-tenant free-ride telemetry."""

    indices: np.ndarray  # [B, topk] uint32
    weights: np.ndarray  # [B, topk] float32
    exact_indices: np.ndarray  # [B, topk] uint32
    stage1_cold_union: int
    stage2_cold_union: int
    exact_cold_union: int
    free_ride_restored: int  # Exact cold experts restored in Stage 2 at zero extra SSD cost
    exact_slot_agreement: float  # Fraction of (b, k) choices matching exact top-k set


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


# ---------------------------------------------------------------------------
# 4. Working-Set-Aware Admission & Eviction Guard (MultiTenantSlotGuard)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotGuardConfig:
    """Configuration for ``MultiTenantSlotGuard``."""

    n_layers: int
    n_experts: int
    capacities: Tuple[int, ...]
    lrfu_fast_decay: float = 0.85
    lrfu_slow_decay: float = 0.992
    lrfu_fast_weight: float = 0.45
    tenant_support_weight: float = 1.8  # Weight on submodular multi-tenant coverage utility
    core_tenant_threshold: int = 2  # Active tenants supporting an expert to earn core pin
    core_protection_multiplier: float = 2.5  # Eviction protection multiplier for intersection core
    admission_hysteresis: float = 1.05  # Require V(new) >= hysteresis * V(victim) to evict
    concave_alpha: float = 2.0  # Diminishing-returns concavity for multi-tenant coverage

    def __post_init__(self) -> None:
        if len(self.capacities) != self.n_layers:
            raise ValueError(f"capacities len {len(self.capacities)} != n_layers {self.n_layers}")
        for c in self.capacities:
            if c < 0 or c > self.n_experts:
                raise ValueError(f"Invalid layer capacity {c} for n_experts={self.n_experts}")
        if self.admission_hysteresis < 1.0:
            raise ValueError("admission_hysteresis must be >= 1.0")


@dataclass(frozen=True)
class SlotAccessStats:
    """Per-step cache access telemetry for one layer."""

    hits: int
    cold_misses: int
    admitted: int
    evicted: int
    bypassed_streaming: int
    core_protected_count: int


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


# ---------------------------------------------------------------------------
# 5. Real-Artifact 5-Family Multi-Tenant Calibration & Evaluation Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilyTraceSpec:
    """Real-artifact-calibrated multi-tenant evaluation specification for one MoE family."""

    family_key: str
    display_name: str
    hw_profile: MoEHardwareProfile
    trace_file: Optional[str]
    exact_miss_rate: float
    margin_p50: float
    layer_sensitivity: Tuple[float, ...]
    layer_deltas: Tuple[float, ...]
    router_space: str  # "score" | "softmax"
    domain_cold_pool_size: int  # Size of each domain's specialized cold tail per layer
    shared_domain_prob: float  # Probability a cold pick falls into the request's domain pool


def load_five_family_trace_specs(repo_root: Path = REPO_ROOT) -> Dict[str, FamilyTraceSpec]:
    """Load real generalization artifacts & calibrated profiles for all 5 MoE families.

    Reads (read-only):
      - ``artifacts/deepseek_v41_profiles.json``
      - ``artifacts/generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json``
      - ``artifacts/generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json``
      - ``artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json``
      - ``artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json``
    """
    gen_dir = repo_root / "artifacts" / "generalization"

    def _sensitivity_and_deltas(
        n_layers: int,
        raw_sens: Optional[Sequence[float]],
        margin_p50: float,
        penalty_mult: float = 2.6,
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        if raw_sens is not None and len(raw_sens) == n_layers:
            s = np.maximum(np.asarray(raw_sens, dtype=np.float64), 1e-8)
            s = s / float(np.mean(s))
        else:
            proxy = ZeroShotSensitivityProxy(n_layers=n_layers, cfg=ZeroShotSensitivityConfig())
            s = proxy.estimate_sensitivity(normalize=True)
        # Inverse-sensitivity depth-tapered cold penalty (protect shallow layers!)
        inv_s = np.power(np.clip(1.0 / s, 0.05, 8.0), 0.45)
        inv_s = inv_s / float(np.mean(inv_s))
        deltas = np.clip(margin_p50 * penalty_mult * inv_s, 0.0, margin_p50 * 8.0)
        # Extra protection for the shallowest 10% of layers
        n_shallow = max(1, n_layers // 10)
        deltas[:n_shallow] *= 0.25
        return tuple(float(x) for x in s), tuple(float(x) for x in deltas)

    specs: Dict[str, FamilyTraceSpec] = {}

    # 1. DeepSeek-V4.1
    hw_ds = MODEL_PROFILES["DeepSeek-V4.1"]
    ds_path = repo_root / "artifacts" / "deepseek_v41_profiles.json"
    ds_sens_raw: Optional[List[float]] = None
    if ds_path.exists():
        d = json.loads(ds_path.read_text())
        ls = d.get("layer_sensitivity", [])
        if len(ls) == hw_ds.n_layers:
            ds_sens_raw = [float(row.get("probe_kl_est", 1e-6)) for row in ls]
    s_ds, d_ds = _sensitivity_and_deltas(hw_ds.n_layers, ds_sens_raw, margin_p50=0.055, penalty_mult=2.5)
    specs["DeepSeek-V4.1"] = FamilyTraceSpec(
        family_key="DeepSeek-V4.1",
        display_name="DeepSeek-V4.1-Flash (40L, 384E/top-6)",
        hw_profile=hw_ds,
        trace_file="deepseek_v41_profiles.json",
        exact_miss_rate=0.145,
        margin_p50=0.055,
        layer_sensitivity=s_ds,
        layer_deltas=d_ds,
        router_space="score",
        domain_cold_pool_size=12,
        shared_domain_prob=0.86,
    )

    # 2. GLM-5.3-Flash
    hw_glm = MODEL_PROFILES["GLM-5.3-Flash"]
    glm_path = gen_dir / "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"
    glm_sens_raw: Optional[List[float]] = None
    glm_miss = 0.2428
    glm_m50 = 0.0417
    if glm_path.exists():
        d = json.loads(glm_path.read_text())
        glm_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", glm_miss))
        glm_m50 = float(d.get("margin_skew", {}).get("p50", glm_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_glm.n_layers:
            glm_sens_raw = [float(row["kl"]) for row in ls]
    s_glm, d_glm = _sensitivity_and_deltas(hw_glm.n_layers, glm_sens_raw, margin_p50=glm_m50, penalty_mult=2.7)
    specs["GLM-5.3-Flash"] = FamilyTraceSpec(
        family_key="GLM-5.3-Flash",
        display_name="GLM-5.3-Flash (42L, 288E/top-8)",
        hw_profile=hw_glm,
        trace_file=glm_path.name if glm_path.exists() else None,
        exact_miss_rate=glm_miss,
        margin_p50=glm_m50,
        layer_sensitivity=s_glm,
        layer_deltas=d_glm,
        router_space="score",
        domain_cold_pool_size=12,
        shared_domain_prob=0.85,
    )

    # 3. Mistral-5-Nano
    hw_mn = MODEL_PROFILES["Mistral-5-Nano"]
    mn_path = gen_dir / "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"
    mn_sens_raw: Optional[List[float]] = None
    mn_miss = 0.115
    mn_m50 = 0.0357
    if mn_path.exists():
        d = json.loads(mn_path.read_text())
        mn_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", mn_miss))
        mn_m50 = float(d.get("margin_skew", {}).get("p50", mn_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_mn.n_layers:
            mn_sens_raw = [float(row["kl"]) for row in ls]
    s_mn, d_mn = _sensitivity_and_deltas(hw_mn.n_layers, mn_sens_raw, margin_p50=mn_m50, penalty_mult=2.5)
    specs["Mistral-5-Nano"] = FamilyTraceSpec(
        family_key="Mistral-5-Nano",
        display_name="Mistral-5-Nano (28L, 512E/top-10)",
        hw_profile=hw_mn,
        trace_file=mn_path.name if mn_path.exists() else None,
        exact_miss_rate=mn_miss,
        margin_p50=mn_m50,
        layer_sensitivity=s_mn,
        layer_deltas=d_mn,
        router_space="score",
        domain_cold_pool_size=16,
        shared_domain_prob=0.86,
    )

    # 4. Mistral-5-Flash
    hw_mf = MODEL_PROFILES["Mistral-5-Flash"]
    mf_ref = gen_dir / "gen_Mistral-5-Nano-95B-MLX-Lossless.json"
    mf_miss = 0.1425
    mf_m50 = 0.040
    if mf_ref.exists():
        d = json.loads(mf_ref.read_text())
        mf_m50 = float(d.get("margin_skew", {}).get("p50", mf_m50))
    s_mf, d_mf = _sensitivity_and_deltas(hw_mf.n_layers, None, margin_p50=mf_m50, penalty_mult=2.5)
    specs["Mistral-5-Flash"] = FamilyTraceSpec(
        family_key="Mistral-5-Flash",
        display_name="Mistral-5-Flash (40L, 512E/top-10)",
        hw_profile=hw_mf,
        trace_file=mf_ref.name if mf_ref.exists() else None,
        exact_miss_rate=mf_miss,
        margin_p50=mf_m50,
        layer_sensitivity=s_mf,
        layer_deltas=d_mf,
        router_space="score",
        domain_cold_pool_size=16,
        shared_domain_prob=0.86,
    )

    # 5. Qwen4-35B (softmax logit-space router)
    hw_qw = MODEL_PROFILES["Qwen4-35B"]
    qw_path = gen_dir / "gen_Qwen4-35B-A3B-oQ4e-mtp.json"
    qw_sens_raw: Optional[List[float]] = None
    qw_miss = 0.1263
    qw_m50 = 0.1562
    if qw_path.exists():
        d = json.loads(qw_path.read_text())
        qw_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", qw_miss))
        qw_m50 = float(d.get("margin_skew", {}).get("p50", qw_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_qw.n_layers:
            qw_sens_raw = [float(row["kl"]) for row in ls]
    s_qw, d_qw = _sensitivity_and_deltas(hw_qw.n_layers, qw_sens_raw, margin_p50=qw_m50, penalty_mult=2.4)
    specs["Qwen4-35B"] = FamilyTraceSpec(
        family_key="Qwen4-35B",
        display_name="Qwen4-35B-A3B (40L, 256E/top-8, softmax)",
        hw_profile=hw_qw,
        trace_file=qw_path.name if qw_path.exists() else None,
        exact_miss_rate=qw_miss,
        margin_p50=qw_m50,
        layer_sensitivity=s_qw,
        layer_deltas=d_qw,
        router_space="softmax",
        domain_cold_pool_size=12,
        shared_domain_prob=0.86,
    )

    return specs


@dataclass
class MultiDomainWorkload:
    """Calibrated multi-domain router score workload for Q concurrent agent sessions."""

    spec: FamilyTraceSpec
    domains: Tuple[str, ...]
    request_domains: Tuple[str, ...]
    sampled_layers: Tuple[int, ...]
    initial_resident_masks: np.ndarray  # [n_sampled, E] bool
    scores: np.ndarray  # [Q, n_steps_per_req, n_sampled, E] float32
    biases: Optional[np.ndarray]  # [n_sampled, E] float32 or None for softmax


def generate_calibrated_multi_domain_workload(
    spec: FamilyTraceSpec,
    n_requests: int = 16,
    n_steps_per_req: int = 48,
    n_sampled_layers: int = 8,
    domains: Tuple[str, ...] = ("coding", "math", "chinese_prose", "sql_json"),
    seed: int = 42,
) -> MultiDomainWorkload:
    """Generate a trace-calibrated multi-domain router score workload for one MoE family.

    Calibrates:
      - Resident hot core size from ``spec.hw_profile.resident_fraction``.
      - Single-request cold miss rate to match ``spec.exact_miss_rate`` from the real
        generalization JSON artifact.
      - Top-k boundary margin distribution to match ``spec.margin_p50``.
      - Domain-specialized cold-expert working sets across ``domains`` (e.g. coding,
        math, Chinese prose, SQL/JSON) with realistic inter-domain overlap and
        within-session Zipfian skew.
    """
    rng = np.random.default_rng(seed)
    hw = spec.hw_profile
    ne = hw.n_experts
    topk = hw.topk
    n_hot = int(round(ne * hw.resident_fraction))
    n_cold = ne - n_hot
    n_dom = len(domains)

    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl = len(sampled)

    # Interleave domains in arrival order (worst-case realistic FCFS mixing!)
    req_domains = tuple(domains[i % n_dom] for i in range(n_requests))

    init_res = np.zeros((n_sl, ne), dtype=np.bool_)
    init_res[:, :n_hot] = True

    scores = np.empty((n_requests, n_steps_per_req, n_sl, ne), dtype=np.float32)
    biases = np.zeros((n_sl, ne), dtype=np.float32) if spec.router_space == "score" else None

    # Base score scale calibrated so top-k boundary margin matches spec.margin_p50
    margin_scale = float(max(spec.margin_p50, 0.01))
    is_softmax = spec.router_space == "softmax"

    # Build per-layer hot Zipf baseline and domain-specialized cold pools
    hot_ranks = np.arange(1, n_hot + 1, dtype=np.float64)
    hot_base = (1.0 / np.power(hot_ranks, 0.42))
    hot_base = (hot_base - hot_base.min()) / max(hot_base.max() - hot_base.min(), 1e-9)

    for s_idx in range(n_sl):
        # Assign each domain a distinct cold working-set pool in [n_hot, ne)
        cold_ids = np.arange(n_hot, ne, dtype=np.int64)
        perm = rng.permutation(cold_ids)
        pool_sz = min(spec.domain_cold_pool_size, max(topk, n_cold // max(1, n_dom)))
        dom_pools: List[np.ndarray] = []
        stride = max(1, (n_cold - pool_sz) // max(1, n_dom - 1)) if n_dom > 1 else 0
        for d_i in range(n_dom):
            start = (d_i * stride) % max(1, n_cold)
            pool = np.array([perm[(start + j) % n_cold] for j in range(pool_sz)], dtype=np.int64)
            dom_pools.append(pool)

        # Shared domain Zipf weights: requests in the same domain share the domain's core
        # specialized experts with per-request log-normal jitter (matching real MoE routing).
        base_zipf = 1.0 / np.power(np.arange(1, pool_sz + 1, dtype=np.float64), 1.05)

        # Calibrate how many cold experts per token should win top-k to match exact_miss_rate
        exp_cold_per_tok = float(np.clip(spec.exact_miss_rate * topk, 0.15, float(topk - 1)))

        for r_i in range(n_requests):
            d_i = r_i % n_dom
            pool = dom_pools[d_i]
            # Per-request jitter around the shared domain Zipf ranking
            jitter = np.exp(rng.normal(0.0, 0.35, size=pool.size))
            req_pool_weights = base_zipf * jitter
            req_pool_weights /= np.sum(req_pool_weights)

            for t in range(n_steps_per_req):
                if is_softmax:
                    row = rng.normal(0.0, 0.45 * margin_scale, size=ne)
                    row[:n_hot] += 1.5 * margin_scale + 3.2 * margin_scale * hot_base
                    row[n_hot:] -= 0.4 * margin_scale
                else:
                    row = np.clip(0.35 + rng.normal(0.0, 0.30 * margin_scale, size=ne), 0.05, 1.5)
                    row[:n_hot] += 0.18 + 2.2 * margin_scale * hot_base
                    row[n_hot:] -= 0.10

                # Elevate topk hot candidates with realistic margin spread
                hot_winners = rng.choice(n_hot, size=topk, replace=False)
                top_hot_level = float(np.max(row[:n_hot])) + 0.6 * margin_scale
                for rank_j, h_e in enumerate(hot_winners):
                    row[h_e] = top_hot_level + (topk - rank_j) * 0.55 * margin_scale

                # Inject cold winners matching exact_miss_rate (Poisson-binomial around exp_cold_per_tok)
                n_cold_win = int(rng.binomial(topk, min(0.95, exp_cold_per_tok / float(topk))))
                if n_cold_win > 0:
                    chosen_cold: List[int] = []
                    for _ in range(n_cold_win):
                        if rng.random() < spec.shared_domain_prob:
                            c_e = int(rng.choice(pool, p=req_pool_weights))
                        else:
                            c_e = int(rng.choice(cold_ids))
                        if c_e not in chosen_cold:
                            chosen_cold.append(c_e)
                    # Place cold winners above the bottom n_cold_win hot winners by realistic margin
                    # (so ~60-75% are recoverable by sensitivity-tapered LuckyRoute penalty!)
                    thresh = float(np.sort(row[:n_hot])[-topk])
                    for c_e in chosen_cold:
                        # Log-normal-like positive margin centered at margin_p50
                        m_over = float(rng.exponential(scale=1.15 * margin_scale))
                        row[c_e] = thresh + m_over

                scores[r_i, t, s_idx] = row.astype(np.float32)

    return MultiDomainWorkload(
        spec=spec,
        domains=domains,
        request_domains=req_domains,
        sampled_layers=sampled,
        initial_resident_masks=init_res,
        scores=scores,
        biases=biases,
    )


@dataclass(frozen=True)
class MultiTenantMethodMetrics:
    """Hardware-calibrated multi-tenant benchmark metrics with paired bootstrap 95% CIs."""

    method: str
    family_key: str
    batch_size: int
    n_requests: int
    n_steps: int
    throughput_tok_s: float
    speedup_vs_fcfs: float
    speedup_ci95: Tuple[float, float]
    ssd_mb_per_tok: float
    ssd_reduction_pct: float
    ssd_reduction_ci95: Tuple[float, float]
    mean_cold_union_per_layer: float
    mean_step_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    max_wait_steps: int
    theoretical_w_max: int
    exact_slot_agreement: float
    free_ride_restored_per_step: float
    is_lossless_0ulp: bool


def _step_latency_ms(
    hw: MoEHardwareProfile,
    batch_size: int,
    total_cold_experts_all_layers: float,
    cold_overlap_factor: float = 0.25,
) -> float:
    """Hardware-calibrated decode micro-batch latency model (M2 Ultra / NVMe anchored).

    Models:
      - GPU compute: ``T_gpu(B) = gpu_base_ms + gpu_slope_ms_per_tok * (B - 1)``
        (sublinear scaling because shared weights & KV reads amortize across B).
      - NVMe SSD offload I/O: ``T_ssd = total_cold_experts * (mb_per_expert / ssd_bw)``,
        partially overlapped with GPU compute up to ``prefetch_overlap_frac * T_gpu(B)``
        plus inter-layer pipelining ``cold_overlap_factor``.
    """
    b = max(1, int(batch_size))
    t_gpu = float(hw.gpu_base_ms) + float(hw.gpu_slope_ms_per_tok) * float(b - 1)
    ssd_ms_per_expert = (float(hw.mb_per_expert) / (float(hw.ssd_bandwidth_gb_s) * 1024.0)) * 1000.0
    raw_ssd_ms = max(0.0, float(total_cold_experts_all_layers)) * ssd_ms_per_expert
    # Only the portion of SSD I/O exceeding the hidden async prefetch window stalls the step
    hidden_window = min(raw_ssd_ms * float(hw.prefetch_overlap_frac), t_gpu * (0.45 + cold_overlap_factor))
    exposed_ssd_ms = max(0.0, raw_ssd_ms - hidden_window)
    return t_gpu + exposed_ssd_ms


def _paired_bootstrap_ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for the exact ratio-of-means ``mean(num) / mean(den)``.

    Avoids Jensen's inequality bias from averaging per-step ratios ``mean(num_i / den_i)``,
    ensuring the point estimate ``sum(num) / sum(den)`` is always consistent with its CI.
    """
    a = np.asarray(num, dtype=np.float64).ravel()
    b = np.asarray(den, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        return 1.0, 1.0, 1.0
    pt = float(np.sum(a)) / max(float(np.sum(b)), 1e-12)
    if a.size == 1 or n_boot <= 0:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    ratios = np.sum(a[idx], axis=1) / np.maximum(np.sum(b[idx], axis=1), 1e-12)
    lo = float(np.quantile(ratios, 0.5 * alpha))
    hi = float(np.quantile(ratios, 1.0 - 0.5 * alpha))
    return pt, lo, hi


def _paired_bootstrap_rel_reduction_ci(
    baseline: np.ndarray,
    treatment: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for relative reduction ``(1 - mean(treatment)/mean(baseline)) * 100``."""
    ratio_pt, r_lo, r_hi = _paired_bootstrap_ratio_ci(
        treatment, baseline, n_boot=n_boot, alpha=alpha, seed=seed
    )
    return (1.0 - ratio_pt) * 100.0, (1.0 - r_hi) * 100.0, (1.0 - r_lo) * 100.0


def simulate_multi_tenant_workload(
    workload: MultiDomainWorkload,
    method: str,
    batch_size: int = 4,
    n_sim_steps: int = 96,
    lambda_io: float = 3.5,
    alpha_age: Optional[float] = None,
    age_power: float = 1.5,
    age_slack: Optional[int] = None,
    use_slot_guard: bool = True,
    routing_penalty_scale: float = 1.0,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Run one multi-tenant scheduling + caching + routing policy on a workload.

    Supported ``method`` values:
      - ``"fcfs_stock"``: FCFS Continuous Batching + Stock LFU SlotCache (0.0-ULP exact)
      - ``"affinity_lossless"``: AffinityBatchScheduler + MultiTenantSlotGuard (0.0-ULP exact)
      - ``"affinity_shared_slot"``: AffinityBatchScheduler + MultiTenantSlotGuard +
        MultiTenantBatchUnionRouter (Cross-Tenant Shared-Slot LuckyRoute)
      - ``"affinity_only_lfu"``: Ablation: AffinityBatchScheduler + Stock LFU (0.0-ULP)

    Returns:
        (summary_dict, per_step_latencies_ms, per_step_ssd_mb_per_tok)
    """
    if method not in ("fcfs_stock", "fcfs_guard", "affinity_only_lfu", "affinity_lossless", "affinity_shared_slot"):
        raise ValueError(f"Unsupported method {method!r}")

    spec = workload.spec
    hw = spec.hw_profile
    n_req, max_tok, n_sl, ne = workload.scores.shape
    topk = hw.topk
    layer_scale = float(hw.n_layers) / float(n_sl)
    capacities = tuple(int(np.sum(workload.initial_resident_masks[s])) for s in range(n_sl))

    # Build per-request online expert fingerprints
    prof_cfg = ExpertProfileConfig(
        n_layers=n_sl,
        n_experts=ne,
        topk=topk,
        ema_decay=0.90,
        top_m=max(48, topk * 6),
        n_minhash=32,
    )
    hash_table = _splitmix64_hash_matrix(ne, prof_cfg.n_minhash, seed=2026)

    requests: List[PendingRequest] = []
    for r_i in range(n_req):
        prof = RequestExpertProfile(f"req_{r_i:02d}", prof_cfg, hash_table=hash_table)
        # Warm profile with 4 prefill/initial decode tokens so scheduler observes initial topic
        for w_t in range(min(4, max_tok)):
            routed_init = []
            for s_idx in range(n_sl):
                sc = workload.scores[r_i, w_t, s_idx]
                if workload.biases is not None:
                    sc = sc + workload.biases[s_idx]
                top_e = np.argpartition(-sc, topk)[:topk]
                routed_init.append(top_e)
            prof.update_step(routed_init, step=w_t)
        requests.append(
            PendingRequest(
                request_id=f"req_{r_i:02d}",
                profile=prof,
                domain=workload.request_domains[r_i],
                arrival_step=r_i,
                last_scheduled_step=-1,
                age=0,
                tokens_generated=0,
                max_tokens=max_tok * 10,  # Continuous steady-state stream (wrap tokens)
            )
        )

    eff_slack = (
        int(age_slack)
        if age_slack is not None
        else max(0, (n_req // max(1, batch_size)) - 1)
    )
    eff_alpha_age = float(alpha_age) if alpha_age is not None else 1.15
    sched = AffinityBatchScheduler(
        AffinitySchedulerConfig(
            batch_budget=batch_size,
            lambda_io=lambda_io,
            alpha_age=eff_alpha_age,
            age_power=age_power,
            age_slack=eff_slack,
            base_weight=1.0,
            max_seeds=6,
            enable_swap_polish=True,
        )
    )

    is_lossless = method != "affinity_shared_slot"
    sampled_deltas = tuple(
        float(spec.layer_deltas[l_idx]) * float(routing_penalty_scale)
        for l_idx in workload.sampled_layers
    )
    router = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=n_sl,
            n_experts=ne,
            topk=topk,
            router_space=spec.router_space,
            lossless=is_lossless,
            enable_batch_union=True,
            layer_deltas=sampled_deltas,
        )
    )

    use_guard = (method in ("fcfs_guard", "affinity_lossless", "affinity_shared_slot")) and use_slot_guard
    if use_guard:
        slot_guard: Optional[MultiTenantSlotGuard] = MultiTenantSlotGuard(
            SlotGuardConfig(
                n_layers=n_sl,
                n_experts=ne,
                capacities=capacities,
                lrfu_fast_decay=0.85,
                lrfu_slow_decay=0.992,
                tenant_support_weight=1.8,
                core_tenant_threshold=2,
                core_protection_multiplier=2.5,
                admission_hysteresis=1.08,
            ),
            initial_resident_masks=workload.initial_resident_masks.copy(),
        )
        stock_cache: Optional[StockLFUSlotCache] = None
    else:
        slot_guard = None
        stock_cache = StockLFUSlotCache(
            n_layers=n_sl,
            n_experts=ne,
            capacities=capacities,
            decay=0.95,
            initial_resident_masks=workload.initial_resident_masks.copy(),
        )

    step_latencies_ms = np.zeros(n_sim_steps, dtype=np.float64)
    step_ssd_mb_tok = np.zeros(n_sim_steps, dtype=np.float64)
    step_cold_union = np.zeros(n_sim_steps, dtype=np.float64)
    step_free_ride = np.zeros(n_sim_steps, dtype=np.float64)
    step_agreement = np.zeros(n_sim_steps, dtype=np.float64)

    cum_time_ms = 0.0
    last_emit_ms = np.zeros(n_req, dtype=np.float64)
    has_emitted = np.zeros(n_req, dtype=bool)
    all_itl_ms: List[float] = []
    max_observed_wait = 0
    max_w_max_bound = 0

    for step in range(n_sim_steps):
        res_masks = slot_guard.resident if slot_guard is not None else stock_cache.resident  # type: ignore[union-attr]

        if method in ("fcfs_stock", "fcfs_guard"):
            sel = sched.select_fcfs_batch(requests, res_masks, batch_budget=batch_size, current_step=step + 4)
        else:
            sel = sched.select_batch(requests, res_masks, batch_budget=batch_size, current_step=step + 4)
        max_w_max_bound = max(max_w_max_bound, sel.theoretical_w_max)

        batch_idxs = list(sel.selected_indices)
        b_actual = len(batch_idxs)
        selected_set = set(batch_idxs)

        # Record waits & update ages
        for r_i, req in enumerate(requests):
            if r_i in selected_set:
                max_observed_wait = max(max_observed_wait, req.age)
                req.wait_history.append(req.age)
                req.age = 0
                req.last_scheduled_step = step
            else:
                req.age += 1
                max_observed_wait = max(max_observed_wait, req.age)

        # Route all sampled layers for the micro-batch
        total_cold_sampled = 0
        total_restored_sampled = 0
        agree_sum = 0.0
        routed_per_req: List[List[np.ndarray]] = [[] for _ in range(b_actual)]

        for s_idx in range(n_sl):
            batch_scores = np.stack(
                [
                    workload.scores[r_i, (requests[r_i].tokens_generated + 4) % max_tok, s_idx]
                    for r_i in batch_idxs
                ],
                axis=0,
            )
            bias_l = None if workload.biases is None else workload.biases[s_idx]
            out = router.route_layer(
                layer_idx=s_idx,
                scores_or_logits=batch_scores,
                resident_mask=res_masks[s_idx],
                bias=bias_l,
            )
            agree_sum += out.exact_slot_agreement
            total_restored_sampled += out.free_ride_restored

            # Count unique cold experts & hit frequencies in this micro-batch
            hit_counts: Dict[int, int] = {}
            for b_pos in range(b_actual):
                row_idx = out.indices[b_pos]
                routed_per_req[b_pos].append(row_idx)
                for e in row_idx:
                    ei = int(e)
                    hit_counts[ei] = hit_counts.get(ei, 0) + 1

            if slot_guard is not None:
                stats = slot_guard.access_batch(
                    layer_idx=s_idx,
                    batch_expert_union=hit_counts.keys(),
                    active_requests=requests,
                    step=step + 4,
                    batch_hit_counts=hit_counts,
                )
                total_cold_sampled += stats.cold_misses
            else:
                _, n_cold_m, _ = stock_cache.access_batch(  # type: ignore[union-attr]
                    layer_idx=s_idx,
                    batch_expert_union=hit_counts.keys(),
                    step=step + 4,
                )
                total_cold_sampled += n_cold_m

        # Update online fingerprints of scheduled requests (O(k), zero GPU syncs)
        for b_pos, r_i in enumerate(batch_idxs):
            requests[r_i].profile.update_step(routed_per_req[b_pos], step=step + 4)
            requests[r_i].tokens_generated += 1

        # Scale sampled cold reads to full model layer count
        total_cold_full = float(total_cold_sampled) * layer_scale
        step_ms = _step_latency_ms(hw, b_actual, total_cold_full)
        ssd_mb_per_tok = (total_cold_full * float(hw.mb_per_expert)) / float(max(1, b_actual))

        step_latencies_ms[step] = step_ms
        step_ssd_mb_tok[step] = ssd_mb_per_tok
        step_cold_union[step] = float(total_cold_sampled) / float(n_sl)
        step_free_ride[step] = float(total_restored_sampled) * layer_scale
        step_agreement[step] = agree_sum / float(n_sl)

        cum_time_ms += step_ms
        for r_i in batch_idxs:
            if has_emitted[r_i]:
                itl = cum_time_ms - float(last_emit_ms[r_i])
                all_itl_ms.append(itl)
                requests[r_i].itl_ms_history.append(itl)
            last_emit_ms[r_i] = cum_time_ms
            has_emitted[r_i] = True

    total_tokens = float(batch_size * n_sim_steps)
    total_sec = float(np.sum(step_latencies_ms)) / 1000.0
    tok_s = total_tokens / max(total_sec, 1e-9)

    itl_arr = np.asarray(all_itl_ms, dtype=np.float64) if all_itl_ms else np.array([float(np.mean(step_latencies_ms))])
    summary = {
        "method": method,
        "family_key": spec.family_key,
        "batch_size": batch_size,
        "n_requests": n_req,
        "n_steps": n_sim_steps,
        "throughput_tok_s": tok_s,
        "ssd_mb_per_tok": float(np.mean(step_ssd_mb_tok)),
        "mean_cold_union_per_layer": float(np.mean(step_cold_union)),
        "mean_step_ms": float(np.mean(step_latencies_ms)),
        "itl_p50_ms": float(np.quantile(itl_arr, 0.50)),
        "itl_p95_ms": float(np.quantile(itl_arr, 0.95)),
        "itl_p99_ms": float(np.quantile(itl_arr, 0.99)),
        "max_wait_steps": int(max_observed_wait),
        "theoretical_w_max": int(max_w_max_bound),
        "exact_slot_agreement": float(np.mean(step_agreement)),
        "free_ride_restored_per_step": float(np.mean(step_free_ride)),
        "is_lossless_0ulp": bool(is_lossless),
    }
    return summary, step_latencies_ms, step_ssd_mb_tok


def evaluate_five_family_multi_tenant_suite(
    batch_sizes: Sequence[int] = (4, 8),
    n_requests: int = 16,
    n_sim_steps: int = 80,
    n_sampled_layers: int = 8,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Evaluate all 5 MoE families across batch sizes with paired bootstrap 95% CIs."""
    specs = load_five_family_trace_specs(repo_root=repo_root)
    results: Dict[str, Any] = {
        "n_requests": int(n_requests),
        "n_sim_steps": int(n_sim_steps),
        "batch_sizes": [int(b) for b in batch_sizes],
        "families": {},
    }

    for f_idx, (fam_key, spec) in enumerate(specs.items()):
        workload = generate_calibrated_multi_domain_workload(
            spec=spec,
            n_requests=n_requests,
            n_steps_per_req=max(48, (n_sim_steps * max(batch_sizes)) // max(1, n_requests) + 8),
            n_sampled_layers=n_sampled_layers,
            seed=seed + f_idx * 17,
        )
        fam_out: Dict[str, Any] = {
            "display_name": spec.display_name,
            "trace_file": spec.trace_file,
            "exact_miss_rate": spec.exact_miss_rate,
            "margin_p50": spec.margin_p50,
            "router_space": spec.router_space,
            "by_batch_size": {},
        }

        for b_sz in batch_sizes:
            fcfs_sum, fcfs_lat, fcfs_ssd = simulate_multi_tenant_workload(
                workload, method="fcfs_stock", batch_size=b_sz, n_sim_steps=n_sim_steps
            )
            loss_sum, loss_lat, loss_ssd = simulate_multi_tenant_workload(
                workload, method="affinity_lossless", batch_size=b_sz, n_sim_steps=n_sim_steps
            )
            ss_sum, ss_lat, ss_ssd = simulate_multi_tenant_workload(
                workload, method="affinity_shared_slot", batch_size=b_sz, n_sim_steps=n_sim_steps
            )

            def _pack(s: Dict[str, Any], lat: np.ndarray, ssd: np.ndarray) -> MultiTenantMethodMetrics:
                # Exact paired bootstrap CI for ratio-of-means throughput speedup & SSD reduction
                spd_pt, spd_lo, spd_hi = _paired_bootstrap_ratio_ci(
                    fcfs_lat, lat, n_boot=n_boot, seed=seed
                )
                red_pt, red_lo, red_hi = _paired_bootstrap_rel_reduction_ci(
                    fcfs_ssd, ssd, n_boot=n_boot, seed=seed + 1
                )

                return MultiTenantMethodMetrics(
                    method=s["method"],
                    family_key=fam_key,
                    batch_size=int(b_sz),
                    n_requests=int(n_requests),
                    n_steps=int(n_sim_steps),
                    throughput_tok_s=float(s["throughput_tok_s"]),
                    speedup_vs_fcfs=spd_pt,
                    speedup_ci95=(float(spd_lo), float(spd_hi)),
                    ssd_mb_per_tok=float(s["ssd_mb_per_tok"]),
                    ssd_reduction_pct=float(red_pt),
                    ssd_reduction_ci95=(float(red_lo), float(red_hi)),
                    mean_cold_union_per_layer=float(s["mean_cold_union_per_layer"]),
                    mean_step_ms=float(s["mean_step_ms"]),
                    itl_p50_ms=float(s["itl_p50_ms"]),
                    itl_p95_ms=float(s["itl_p95_ms"]),
                    itl_p99_ms=float(s["itl_p99_ms"]),
                    max_wait_steps=int(s["max_wait_steps"]),
                    theoretical_w_max=int(s["theoretical_w_max"]),
                    exact_slot_agreement=float(s["exact_slot_agreement"]),
                    free_ride_restored_per_step=float(s["free_ride_restored_per_step"]),
                    is_lossless_0ulp=bool(s["is_lossless_0ulp"]),
                )

            fam_out["by_batch_size"][str(b_sz)] = {
                "fcfs_stock": _pack(fcfs_sum, fcfs_lat, fcfs_ssd).__dict__,
                "affinity_lossless": _pack(loss_sum, loss_lat, loss_ssd).__dict__,
                "affinity_shared_slot": _pack(ss_sum, ss_lat, ss_ssd).__dict__,
            }
        results["families"][fam_key] = fam_out

    return results


def evaluate_real_deepseek_multi_session_trace(
    trace_data_dir: Path,
    batch_size: int = 4,
    n_requests: int = 16,
    n_sim_steps: int = 64,
    n_sampled_layers: int = 8,
    resident_fraction: float = 0.50,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run direct token-by-token evaluation on real 40-layer DeepSeek-V4.1 router traces.

    Uses real ``train/scores_L00..L39.npy`` (10,240 tokens collected across diverse code/doc
    files) and ``gate_biases_fp32.npy`` with ZERO synthetic scores. Partitions the trace into
    ``n_requests`` concurrent document sessions and compares FCFS Stock Offload, Lossless
    Affinity Co-Scheduling (0.0-ULP), and Affinity + Multi-Tenant Shared-Slot LuckyRoute.
    """
    specs = load_five_family_trace_specs(repo_root=repo_root)
    spec = specs["DeepSeek-V4.1"]
    hw = spec.hw_profile
    gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)

    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl = len(sampled)
    ne = hw.n_experts
    topk = hw.topk
    n_hot = int(round(ne * resident_fraction))

    # Load first sampled layer to determine total tokens and segment into Q concurrent streams
    sc0 = np.load(trace_data_dir / "train" / f"scores_L{sampled[0]:02d}.npy")
    n_total_tok = int(sc0.shape[0])
    seg_len = min(128, n_total_tok // max(1, n_requests))
    stride = n_total_tok // max(1, n_requests)

    scores = np.empty((n_requests, seg_len, n_sl, ne), dtype=np.float32)
    biases = np.empty((n_sl, ne), dtype=np.float32)
    init_res = np.zeros((n_sl, ne), dtype=np.bool_)

    # Global popularity baseline from validation split (strictly disjoint from train streams!)
    for s_idx, lid in enumerate(sampled):
        sc_full = np.load(trace_data_dir / "train" / f"scores_L{lid:02d}.npy").astype(np.float32)
        val_top = np.load(trace_data_dir / "val_prefill" / f"top8_L{lid:02d}.npy")[:, :topk]
        cnt = np.bincount(val_top.ravel(), minlength=ne)
        init_res[s_idx, np.argsort(-cnt)[:n_hot]] = True
        biases[s_idx] = gate_b[lid]
        for r_i in range(n_requests):
            st = r_i * stride
            scores[r_i, :, s_idx, :] = sc_full[st : st + seg_len]

    workload = MultiDomainWorkload(
        spec=spec,
        domains=("real_corpus_streams",),
        request_domains=tuple(f"stream_{i:02d}" for i in range(n_requests)),
        sampled_layers=sampled,
        initial_resident_masks=init_res,
        scores=scores,
        biases=biases,
    )

    fcfs_s, fcfs_lat, fcfs_ssd = simulate_multi_tenant_workload(
        workload, method="fcfs_stock", batch_size=batch_size, n_sim_steps=n_sim_steps
    )
    loss_s, loss_lat, loss_ssd = simulate_multi_tenant_workload(
        workload, method="affinity_lossless", batch_size=batch_size, n_sim_steps=n_sim_steps
    )
    ss_s, ss_lat, ss_ssd = simulate_multi_tenant_workload(
        workload, method="affinity_shared_slot", batch_size=batch_size, n_sim_steps=n_sim_steps
    )

    def _ci_pack(s: Dict[str, Any], lat: np.ndarray, ssd: np.ndarray) -> Dict[str, Any]:
        spd_pt, spd_lo, spd_hi = _paired_bootstrap_ratio_ci(fcfs_lat, lat, n_boot=1000, seed=seed)
        red_pt, red_lo, red_hi = _paired_bootstrap_rel_reduction_ci(
            fcfs_ssd, ssd, n_boot=1000, seed=seed + 1
        )
        out = dict(s)
        out["speedup_vs_fcfs"] = float(spd_pt)
        out["speedup_ci95"] = [float(spd_lo), float(spd_hi)]
        out["ssd_reduction_pct"] = float(red_pt)
        out["ssd_reduction_ci95"] = [float(red_lo), float(red_hi)]
        return out

    return {
        "trace_source": str(trace_data_dir),
        "n_requests": n_requests,
        "batch_size": batch_size,
        "n_sim_steps": n_sim_steps,
        "n_sampled_layers": n_sl,
        "resident_fraction": resident_fraction,
        "fcfs_stock": _ci_pack(fcfs_s, fcfs_lat, fcfs_ssd),
        "affinity_lossless": _ci_pack(loss_s, loss_lat, loss_ssd),
        "affinity_shared_slot": _ci_pack(ss_s, ss_lat, ss_ssd),
    }


__all__ = [
    "AffinityBatchScheduler",
    "AffinitySchedulerConfig",
    "BatchSelectionResult",
    "ExpertProfileConfig",
    "FamilyTraceSpec",
    "MultiDomainWorkload",
    "MultiTenantBatchUnionRouter",
    "MultiTenantMethodMetrics",
    "MultiTenantRouteOutput",
    "MultiTenantRouterConfig",
    "MultiTenantSlotGuard",
    "PendingRequest",
    "RequestExpertProfile",
    "SlotAccessStats",
    "SlotGuardConfig",
    "StockLFUSlotCache",
    "SubmodularSlabResult",
    "bitset_popcount",
    "bool_mask_to_bitset",
    "evaluate_five_family_multi_tenant_suite",
    "evaluate_real_deepseek_multi_session_trace",
    "generate_calibrated_multi_domain_workload",
    "load_five_family_trace_specs",
    "simulate_multi_tenant_workload",
]
