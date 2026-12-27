"""Batch scheduler helpers, bitsets, and data structures."""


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

