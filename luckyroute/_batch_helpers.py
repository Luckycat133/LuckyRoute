"""Batch scheduler helpers, bitsets, and data structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from luckyroute.burst_spec import MoEHardwareProfile
from luckyroute.dynamic_router import EntropyGateConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPLITMIX_C1 = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)
_UINT64_MAX = np.uint64(0xFFFFFFFFFFFFFFFF)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _splitmix64_hash_matrix(n_experts: int, n_hashes: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    salts = rng.integers(1, 1 << 63, size=n_hashes, dtype=np.uint64)
    z = np.arange(n_experts, dtype=np.uint64)[None, :] + salts[:, None] + _SPLITMIX_C1
    z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_M1
    z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_M2
    return z ^ (z >> np.uint64(31))


def bitset_popcount(words: np.ndarray) -> int:
    arr = np.ascontiguousarray(words, dtype=np.uint64)
    return 0 if arr.size == 0 else int(np.sum(_POPCOUNT_LUT[arr.view(np.uint8)]))


def bool_mask_to_bitset(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=np.bool_)
    n_words = (m.shape[-1] + 63) // 64
    pad = n_words * 64 - m.shape[-1]
    if pad > 0:
        m = np.pad(m, [(0, 0)] * (m.ndim - 1) + [(0, pad)], constant_values=False)
    return np.ascontiguousarray(np.packbits(m, axis=-1, bitorder="little")).view(np.uint64)


@dataclass(frozen=True)
class ExpertProfileConfig:
    n_layers: int
    n_experts: int
    topk: int
    ema_decay: float = 0.88
    top_m: int = 48
    n_minhash: int = 32
    tracked_layers: Optional[Tuple[int, ...]] = None
    prob_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0 or self.topk <= 0 or self.topk > self.n_experts:
            raise ValueError("Invalid ExpertProfileConfig dimensions")
        if not (0.0 < self.ema_decay < 1.0) or self.top_m < self.topk or self.n_minhash < 0:
            raise ValueError("Invalid ExpertProfileConfig decay/top_m/n_minhash")


class RequestExpertProfile:
    def __init__(self, request_id: str, cfg: ExpertProfileConfig, hash_table: Optional[np.ndarray] = None) -> None:
        self.request_id = str(request_id)
        self.cfg = cfg
        self.tracked_layers: Tuple[int, ...] = tuple(range(cfg.n_layers)) if cfg.tracked_layers is None else tuple(int(l) for l in cfg.tracked_layers)  # noqa: E741
        self._layer_to_slot: Dict[int, int] = {l: i for i, l in enumerate(self.tracked_layers)}  # noqa: E741
        self.n_tracked = len(self.tracked_layers)
        self.n_words = (cfg.n_experts + 63) // 64
        self._weights: List[Dict[int, float]] = [{} for _ in range(self.n_tracked)]
        self._mass_ema = np.zeros(self.n_tracked, dtype=np.float64)
        self._last_step = np.full(self.n_tracked, -1, dtype=np.int64)
        self.total_updates = 0
        self.bitset = np.zeros((self.n_tracked, self.n_words), dtype=np.uint64)
        self._hash_table = hash_table
        self.minhash = np.full(cfg.n_minhash, _UINT64_MAX, dtype=np.uint64) if cfg.n_minhash > 0 else np.empty(0, dtype=np.uint64)

    def memory_bytes(self) -> int:
        return int(self.bitset.nbytes + self.minhash.nbytes) + sum(len(d) for d in self._weights) * 8 + self.n_tracked * 16

    def update_layer(self, layer_idx: int, routed_experts: Sequence[int] | np.ndarray, step: int) -> None:
        slot = self._layer_to_slot.get(int(layer_idx))
        if slot is None:
            return
        step_i, prev = int(step), int(self._last_step[slot])
        w_map = self._weights[slot]
        if prev >= 0 and step_i > prev:
            decay = float(self.cfg.ema_decay ** (step_i - prev))
            if decay < 1e-6:
                w_map.clear()
                self._mass_ema[slot] = 0.0
            else:
                for eid in list(w_map):
                    nv = w_map[eid] * decay
                    if nv < 1e-4:
                        del w_map[eid]
                    else:
                        w_map[eid] = nv
                self._mass_ema[slot] *= decay
        self._last_step[slot] = step_i
        for e_raw in np.asarray(routed_experts, dtype=np.int64).ravel():
            eid = int(e_raw)
            if 0 <= eid < self.cfg.n_experts:
                w_map[eid] = w_map.get(eid, 0.0) + 1.0
                self._mass_ema[slot] += 1.0
        if len(w_map) > self.cfg.top_m:
            keep = sorted(w_map.items(), key=lambda kv: (-kv[1], kv[0]))[: self.cfg.top_m]
            w_map.clear()
            w_map.update(keep)
        self.bitset[slot].fill(np.uint64(0))
        for eid in w_map:
            self.bitset[slot, eid >> 6] |= np.uint64(1) << np.uint64(eid & 63)
        if self.cfg.n_minhash > 0 and self._hash_table is not None:
            self._refresh_minhash()

    def update_step(self, routed_by_layer: np.ndarray | Sequence[Sequence[int]], step: int) -> None:
        for l_idx in self.tracked_layers:
            if l_idx < len(routed_by_layer):
                self.update_layer(l_idx, routed_by_layer[l_idx], step=step)
        self.total_updates += 1

    def _refresh_minhash(self) -> None:
        if self.cfg.n_minhash <= 0 or self._hash_table is None:
            return
        sig = np.full(self.cfg.n_minhash, _UINT64_MAX, dtype=np.uint64)
        ne = self.cfg.n_experts
        for slot, w_map in enumerate(self._weights):
            if not w_map:
                continue
            offset = (slot * 131) % ne
            idxs = np.array([(eid + offset) % ne for eid in w_map], dtype=np.int64)
            np.minimum(sig, np.min(self._hash_table[:, idxs], axis=1), out=sig)
        self.minhash = sig

    def activation_probs_for_slot(self, slot: int, current_step: Optional[int] = None) -> Dict[int, float]:
        w_map = self._weights[slot]
        if not w_map:
            return {}
        mass = float(self._mass_ema[slot])
        decay = float(self.cfg.ema_decay ** (int(current_step) - int(self._last_step[slot]))) if (current_step is not None and self._last_step[slot] >= 0 and current_step > int(self._last_step[slot])) else 1.0
        mass *= decay
        if mass <= 1e-12:
            return {}
        scale = self.cfg.prob_scale * decay / max(mass / float(self.cfg.topk), 1e-9)
        return {eid: p for eid, val in w_map.items() if (p := min(1.0, max(0.0, val * scale))) > 1e-6}

    def cold_bitset(self, resident_bitsets: np.ndarray) -> np.ndarray:
        res = np.asarray(resident_bitsets, dtype=np.uint64)
        if res.shape[0] == self.cfg.n_layers and self.n_tracked != self.cfg.n_layers:
            res = res[list(self.tracked_layers)]
        return self.bitset & (~res)

    def bitset_jaccard(self, other: "RequestExpertProfile", resident_bitsets: Optional[np.ndarray] = None) -> float:
        a = self.bitset if resident_bitsets is None else self.cold_bitset(resident_bitsets)
        b = other.bitset if resident_bitsets is None else other.cold_bitset(resident_bitsets)
        union = bitset_popcount(a | b)
        return 0.0 if union == 0 else float(bitset_popcount(a & b)) / float(union)

    def minhash_jaccard(self, other: "RequestExpertProfile") -> float:
        if self.minhash.size == 0 or other.minhash.size != self.minhash.size:
            return self.bitset_jaccard(other)
        valid = (self.minhash != _UINT64_MAX) | (other.minhash != _UINT64_MAX)
        n_valid = int(np.sum(valid))
        return 0.0 if n_valid == 0 else float(np.sum((self.minhash == other.minhash) & valid)) / float(n_valid)


@dataclass
class PendingRequest:
    request_id: str
    profile: RequestExpertProfile
    domain: str = "generic"
    arrival_step: int = 0
    last_scheduled_step: int = -1
    age: int = 0
    base_priority: float = 0.0
    lossless_vip: bool = False
    tokens_generated: int = 0
    max_tokens: int = 256
    wait_history: List[int] = field(default_factory=list)
    itl_ms_history: List[float] = field(default_factory=list)

    @property
    def is_finished(self) -> bool:
        return self.tokens_generated >= self.max_tokens


@dataclass(frozen=True)
class AffinitySchedulerConfig:
    batch_budget: int = 4
    lambda_io: float = 1.0
    alpha_age: float = 0.5
    age_power: float = 1.0
    age_slack: int = 0
    age_tie_epsilon: float = 1e-3
    base_weight: float = 1.0
    max_seeds: int = 4
    enable_swap_polish: bool = True
    layer_weights: Optional[Tuple[float, ...]] = None
    cold_start_prior_cost: float = 0.5
    min_batch_fill: bool = True

    def __post_init__(self) -> None:
        if self.batch_budget <= 0 or self.lambda_io < 0.0 or self.alpha_age <= 0.0 or self.age_power < 1.0 or self.age_slack < 0 or self.max_seeds < 1:
            raise ValueError("Invalid AffinitySchedulerConfig")


@dataclass(frozen=True)
class BatchSelectionResult:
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
    selected_experts: Tuple[Tuple[int, int], ...]
    coverage_value: float
    marginal_gains: Tuple[float, ...]


@dataclass(frozen=True)
class MultiTenantRouterConfig:
    n_layers: int
    n_experts: int
    topk: int
    router_space: str = "score"
    route_scale: float = 1.0
    norm_topk_prob: bool = True
    lossless: bool = False
    enable_batch_union: bool = True
    gate_cfg: Optional[EntropyGateConfig] = None
    rank0_scale: float = 0.70
    layer_deltas: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if self.router_space not in ("score", "softmax") or self.n_layers <= 0 or self.n_experts <= 0 or self.topk > self.n_experts:
            raise ValueError("Invalid MultiTenantRouterConfig")


@dataclass(frozen=True)
class MultiTenantRouteOutput:
    indices: np.ndarray
    weights: np.ndarray
    exact_indices: np.ndarray
    stage1_cold_union: int
    stage2_cold_union: int
    exact_cold_union: int
    free_ride_restored: int
    exact_slot_agreement: float


@dataclass(frozen=True)
class SlotGuardConfig:
    n_layers: int
    n_experts: int
    capacities: Tuple[int, ...]
    lrfu_fast_decay: float = 0.85
    lrfu_slow_decay: float = 0.992
    lrfu_fast_weight: float = 0.45
    tenant_support_weight: float = 1.8
    core_tenant_threshold: int = 2
    core_protection_multiplier: float = 2.5
    admission_hysteresis: float = 1.05
    concave_alpha: float = 2.0

    def __post_init__(self) -> None:
        if len(self.capacities) != self.n_layers or self.admission_hysteresis < 1.0 or any(c < 0 or c > self.n_experts for c in self.capacities):
            raise ValueError("Invalid SlotGuardConfig")


@dataclass(frozen=True)
class SlotAccessStats:
    hits: int
    cold_misses: int
    admitted: int
    evicted: int
    bypassed_streaming: int
    core_protected_count: int


@dataclass(frozen=True)
class FamilyTraceSpec:
    family_key: str
    display_name: str
    hw_profile: MoEHardwareProfile
    trace_file: Optional[str]
    exact_miss_rate: float
    margin_p50: float
    layer_sensitivity: Tuple[float, ...]
    layer_deltas: Tuple[float, ...]
    router_space: str
    domain_cold_pool_size: int
    shared_domain_prob: float


@dataclass
class MultiDomainWorkload:
    spec: FamilyTraceSpec
    domains: Tuple[str, ...]
    request_domains: Tuple[str, ...]
    sampled_layers: Tuple[int, ...]
    initial_resident_masks: np.ndarray
    scores: np.ndarray
    biases: Optional[np.ndarray]


@dataclass(frozen=True)
class MultiTenantMethodMetrics:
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
