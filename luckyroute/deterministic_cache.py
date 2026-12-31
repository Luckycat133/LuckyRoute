"""CPU model of logical admission and asynchronous readiness.

Like Prefetch-Steered Routing (arXiv:2610.34721), decisions consult a
logical roster. With identical demand sets, predictions and calls, changing
fetch delays affects only simulated timing. This says nothing about
cross-device floating-point equality, rejected drafts or changed batching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import math

import numpy as np


def _is_strict_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _index(value, stop, label):
    if not _is_strict_int(value) or not 0 <= value < stop:
        raise ValueError(f"invalid {label} index {value!r}")
    return int(value)


def _times(now, fetch):
    if not _is_finite_number(now) or not _is_finite_number(fetch) or min(now, fetch) < 0:
        raise ValueError("expected finite nonnegative times")
    if not math.isfinite(float(now) + float(fetch)):
        raise ValueError("completion time overflow")
    return float(now), float(fetch)


def _sequence(items):
    if isinstance(items, np.ndarray):
        return items.ndim > 0
    return isinstance(items, Sequence) and not isinstance(items, (str, bytes))


@dataclass(frozen=True)
class DeterministicCacheConfig:
    """Configuration for per-layer deterministic logical slot cache.

    Note: This CPU simulation models deterministic logical slot membership and a
    simplified serial-fetch physical stall approximation. It does not guarantee
    cross-device floating-point logit parity in external routers.
    """

    n_layers: int
    n_experts: int
    capacities: Tuple[int, ...]
    max_logical_prefetch_admit: int = 3
    decay: float = 0.96
    eviction_policy: str = "lfu"  # "lfu" or "lru"

    def __post_init__(self) -> None:
        if not _is_strict_int(self.n_layers) or int(self.n_layers) <= 0:
            raise ValueError("n_layers must be a positive integer")
        if not _is_strict_int(self.n_experts) or int(self.n_experts) <= 0:
            raise ValueError("n_experts must be a positive integer")
        if not _sequence(self.capacities):
            raise ValueError("capacities must be a sequence of integers with length equal to n_layers")
        n_layers = int(self.n_layers)
        n_experts = int(self.n_experts)
        if len(self.capacities) != n_layers:
            raise ValueError("capacities length must match n_layers")
        normalized_caps: List[int] = []
        for cap in self.capacities:
            if not _is_strict_int(cap):
                raise ValueError("capacities entries must be integers")
            cap_int = int(cap)
            if cap_int < 1 or cap_int > n_experts:
                raise ValueError("capacities entries must be in [1, n_experts]")
            normalized_caps.append(cap_int)
        if not _is_strict_int(self.max_logical_prefetch_admit) or int(self.max_logical_prefetch_admit) < 0:
            raise ValueError("max_logical_prefetch_admit must be a non-negative integer")
        if not _is_finite_number(self.decay):
            raise ValueError("decay must be a finite number")
        decay_val = float(self.decay)
        if decay_val <= 0.0 or decay_val > 1.0:
            raise ValueError("decay must be in (0.0, 1.0]")
        if self.eviction_policy not in ("lfu", "lru"):
            raise ValueError("eviction_policy must be 'lfu' or 'lru'")
        object.__setattr__(self, "n_layers", n_layers)
        object.__setattr__(self, "n_experts", n_experts)
        object.__setattr__(self, "capacities", tuple(normalized_caps))
        object.__setattr__(self, "max_logical_prefetch_admit", int(self.max_logical_prefetch_admit))
        object.__setattr__(self, "decay", decay_val)


@dataclass
class PhysicalOverlapStats:
    """Latency/overlap telemetry (strictly decoupled from logical state)."""

    logical_hits: int = 0
    logical_misses: int = 0
    prefetch_admitted: int = 0
    physical_ready_on_time: int = 0
    physical_wait_stalls: int = 0
    total_stall_ms: float = 0.0


class DeterministicLogicalSlotCache:
    """Decouples logical residency (governs routing) from physical async SSD timing."""

    def __init__(self, cfg: DeterministicCacheConfig, initial_hot: Optional[Sequence[Sequence[int]]] = None):
        if not isinstance(cfg, DeterministicCacheConfig):
            raise TypeError("cfg must be a DeterministicCacheConfig")
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.step: int = 0

        # Logical state (deterministic function of token history & tie-broken scores in this simulation)
        self.logical_resident: List[np.ndarray] = [
            np.zeros(self.n_experts, dtype=bool) for _ in range(self.n_layers)
        ]
        self.logical_slot_table: List[np.ndarray] = [
            np.full(self.n_experts, -1, dtype=np.int32) for _ in range(self.n_layers)
        ]
        self.logical_freq: List[np.ndarray] = [
            np.zeros(self.n_experts, dtype=np.float64) for _ in range(self.n_layers)
        ]
        self.logical_last_used: List[np.ndarray] = [
            np.full(self.n_experts, -1, dtype=np.int64) for _ in range(self.n_layers)
        ]
        self._slot_to_expert: List[List[int]] = []

        self.physical_ready_at_ms: List[Dict[int, float]] = [{} for _ in range(self.n_layers)]
        self.stats = PhysicalOverlapStats()

        if initial_hot is None:
            initial_hot = ()
        if not _sequence(initial_hot) or len(initial_hot) > self.n_layers:
            raise ValueError("expected at most one initial expert list per layer")
        for lid, cap in enumerate(cfg.capacities):
            ids = initial_hot[lid] if lid < len(initial_hot) else ()
            if not _sequence(ids) or len(ids) > cap:
                raise ValueError("initial list exceeds capacity or is invalid")
            init_ids = [_index(i, self.n_experts, "expert") for i in ids]
            if len(set(init_ids)) != len(init_ids):
                raise ValueError("duplicate initial expert")
            # Deterministically fill any remaining slots up to cap
            if len(init_ids) < cap:
                seen = set(init_ids)
                for e in range(self.n_experts):
                    if e not in seen:
                        init_ids.append(e)
                        seen.add(e)
                        if len(init_ids) == cap:
                            break
            self._slot_to_expert.append(list(init_ids))
            for slot_idx, e in enumerate(init_ids):
                self.logical_resident[lid][e] = True
                self.logical_slot_table[lid][e] = np.int32(slot_idx)
                self.logical_freq[lid][e] = 1.0
                self.logical_last_used[lid][e] = 0
                self.physical_ready_at_ms[lid][e] = 0.0

    def get_logical_mask(self, lid: int) -> np.ndarray:
        """Return a detached copy of the logical residency mask."""
        return self.logical_resident[_index(lid, self.n_layers, "layer")].copy()

    def get_logical_slot_table(self, lid: int) -> np.ndarray:
        """Return int32 logical slot table (>=0 resident, -1 cold) for Metal/NumPy routers."""
        return self.logical_slot_table[_index(lid, self.n_layers, "layer")].copy()

    def _pick_deterministic_victim(self, lid: int, pinned: set[int]) -> int:
        """Deterministic victim selection with strict expert-ID tie-breaking."""
        cap_list = self._slot_to_expert[lid]
        best_slot = -1
        best_key: Optional[Tuple[float, int, int]] = None
        freq = self.logical_freq[lid]
        last = self.logical_last_used[lid]
        use_lru = self.cfg.eviction_policy == "lru"
        for slot_idx, e in enumerate(cap_list):
            if e in pinned:
                continue
            primary = float(last[e]) if use_lru else float(freq[e])
            secondary = int(last[e])
            # Strictly total order: (primary score, last_used step, expert_id)
            key = (primary, secondary, int(e))
            if best_key is None or key < best_key:
                best_key = key
                best_slot = slot_idx
        return best_slot

    def _admit_logical(
        self,
        lid: int,
        expert_id: int,
        pinned: set[int],
        *,
        is_prefetch: bool,
        ready_at_ms: float,
    ) -> bool:
        """Deterministically admit expert_id into logical slot cache if not already resident."""
        if self.logical_resident[lid][expert_id]:
            return False
        cap = len(self._slot_to_expert[lid])
        if cap == 0:
            return False
        victim_slot = self._pick_deterministic_victim(lid, pinned)
        if victim_slot < 0:
            return False
        old_e = self._slot_to_expert[lid][victim_slot]
        self.logical_resident[lid][old_e] = False
        self.logical_slot_table[lid][old_e] = np.int32(-1)
        self.physical_ready_at_ms[lid].pop(old_e, None)

        self._slot_to_expert[lid][victim_slot] = int(expert_id)
        self.logical_resident[lid][expert_id] = True
        self.logical_slot_table[lid][expert_id] = np.int32(victim_slot)
        # Probationary admission weight for prefetched experts to prevent cache pollution
        self.logical_freq[lid][expert_id] = 0.25 if is_prefetch else 1.0
        self.logical_last_used[lid][expert_id] = self.step
        self.physical_ready_at_ms[lid][expert_id] = float(ready_at_ms)
        if is_prefetch:
            self.stats.prefetch_admitted += 1
        return True

    def commit_deterministic_prefetch(
        self,                dst_lid: int,
        candidate_scores: Sequence[Tuple[float, int]],
        *,
        now_ms: float = 0.0,
        ssd_fetch_ms: float = 3.0,
        pinned: Optional[Iterable[int]] = None,
    ) -> List[int]:
        """Admit cold predictions in descending rounded score, then ascending ID."""
        dst_layer = _index(dst_lid, self.n_layers, "layer")
        now_val, fetch_val = _times(now_ms, ssd_fetch_ms)
        limit = self.cfg.max_logical_prefetch_admit
        pin_set = {_index(p, self.n_experts, "expert") for p in (() if pinned is None else pinned)}
        parsed_candidates: List[Tuple[float, int]] = []
        for pair in candidate_scores:
            if not _sequence(pair) or len(pair) != 2 or not _is_finite_number(pair[0]):
                raise ValueError("expected (finite score, expert ID) pairs")
            parsed_candidates.append((float(pair[0]), _index(pair[1], self.n_experts, "expert")))
        ordered = sorted(
            parsed_candidates,
            key=lambda pair: (-round(pair[0], 6), pair[1]),
        )
        admitted: List[int] = []
        for _, e in ordered:
            if len(admitted) >= limit:
                break
            if self.logical_resident[dst_layer][e]:
                continue
            if self._admit_logical(
                dst_layer,
                e,
                pin_set | set(admitted),
                is_prefetch=True,
                ready_at_ms=now_val + fetch_val,
            ):
                admitted.append(e)
        return admitted

    def execute_layer_access(
        self,
        lid: int,
        routed_experts: Sequence[int],
        *,
        now_ms: float = 0.0,
        ssd_fetch_ms: float = 3.0,
    ) -> Tuple[int, float]:
        """Record routed experts at layer `lid`, updating logical cache deterministically.

        Returns `(logical_misses, physical_stall_ms)` using a serial-fetch stall
        approximation independent of sorted expert IDs. Invalid inputs raise
        `ValueError` without mutating cache state.
        """
        layer_id = _index(lid, self.n_layers, "layer")
        now_val, fetch_val = _times(now_ms, ssd_fetch_ms)
        pin_set = {_index(i, self.n_experts, "expert") for i in routed_experts}
        if len(pin_set) > self.cfg.capacities[layer_id]:
            raise ValueError("block demand exceeds layer capacity")

        uniq = sorted(pin_set)
        ready = self.physical_ready_at_ms[layer_id]
        misses = sum(not self.logical_resident[layer_id][e] for e in uniq)
        delay = max((ready.get(e, now_val) - now_val for e in uniq), default=0.)
        stall_ms = max(misses * fetch_val, delay)
        if not math.isfinite(max(now_val, self.stats.total_stall_ms) + stall_ms):
            raise ValueError("stall accounting overflow")
        fetched = 0
        self.step += 1
        self.logical_freq[layer_id] *= float(self.cfg.decay)

        for e in uniq:
            if self.logical_resident[layer_id][e]:
                self.stats.logical_hits += 1
                self.logical_freq[layer_id][e] += 1.0
                self.logical_last_used[layer_id][e] = self.step
                ready_at = self.physical_ready_at_ms[layer_id].get(e, now_val)
                if ready_at > now_val:
                    self.stats.physical_wait_stalls += 1
                else:
                    self.stats.physical_ready_on_time += 1
            else:
                self.stats.logical_misses += 1
                fetched += 1
                self._admit_logical(
                    layer_id,
                    e,
                    pin_set,
                    is_prefetch=False,
                    ready_at_ms=now_val + fetched * fetch_val,
                )

        self.stats.total_stall_ms += stall_ms
        return misses, stall_ms

    def state_digest(self) -> Tuple[Tuple[int, ...], ...]:
        """Membership-only digest of logical resident expert IDs across all layers.

        Captures only sorted resident expert IDs per layer (not slot order,
        frequencies, recency, or physical timestamps).
        """
        return tuple(tuple(sorted(self._slot_to_expert[lid])) for lid in range(self.n_layers))
