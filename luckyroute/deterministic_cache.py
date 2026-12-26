"""Deterministic Logical Cache Contract for Cross-Device Reproducible LuckyRoute.

Inspired by Prefetch-Steered Routing (PSR, arXiv:2610.34721) and generalized to
400B+ NVMe-offloaded MoEs under multi-token speculative verification (nb <= 16):

Problem:
  Combining cache-aware routing (Head 1) with asynchronous NVMe prefetching
  (Head 2 / Co-Activation Clique) normally makes logical routing decisions depend
  on physical SSD I/O completion timing. A fast Gen5 NVMe might finish prefetching
  expert `e` before layer L+1 executes (making `e` appear resident), while a slower
  SSD or busy host finishes after layer L+1 (making `e` appear cold) — causing
  non-deterministic outputs across machines and runs.

Solution (`DeterministicLogicalSlotCache`):
  Separates the **logical cache state** `R_logical[L]` (which strictly governs
  Head 1 routing decisions and is updated ONLY by deterministic rules at layer
  boundaries) from the **physical async staging state** `R_physical[L]` (which
  overlaps NVMe reads in the background):
    1. At layer L, Head 1 routes strictly against `R_logical[L]` (never inspecting
       physical async completion flags!).
    2. Up to `max_logical_admit` deterministic lookahead predictions from layer L-1
       (sorted by score with deterministic tie-breaking by expert ID) are committed
       into `R_logical[L]` under a fixed deterministic eviction rule (pure logical
       LFU/LRU with expert-ID tie-breaking).
    3. Any expert in `R_logical[L] \\ R_physical[L]` simply waits for its already-
       in-flight async NVMe read to land before MatMul — affecting ONLY latency,
       NEVER a single bit of routing or logits!

Guarantee:
  Identical `(prompt, model, policy, capacity)` produces **100% bit-identical
  expert selections and logical eviction histories** across arbitrary SSD speeds
  (1 GB/s USB4, 6 GB/s M2 Ultra NVMe, 14 GB/s PCIe Gen5) and arbitrary async I/O
  jitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DeterministicCacheConfig:
    """Configuration for per-layer deterministic logical slot cache."""

    n_layers: int
    n_experts: int
    capacities: Tuple[int, ...]
    max_logical_prefetch_admit: int = 3
    decay: float = 0.96
    eviction_policy: str = "lfu"  # "lfu" or "lru"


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
        assert len(cfg.capacities) == cfg.n_layers
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.step: int = 0

        # Logical state (100% deterministic function of token history & tie-broken scores)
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

        # Physical async arrival timestamps (ONLY affects simulated/measured stall, NEVER routing!)
        self.physical_ready_at_ms: List[Dict[int, float]] = [{} for _ in range(self.n_layers)]
        self.stats = PhysicalOverlapStats()

        for lid in range(self.n_layers):
            cap = min(int(cfg.capacities[lid]), self.n_experts)
            if initial_hot is not None and lid < len(initial_hot):
                init_ids = [int(e) for e in initial_hot[lid] if 0 <= int(e) < self.n_experts][:cap]
            else:
                init_ids = list(range(cap))
            # Pad deterministically if fewer than cap were provided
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
        """Return read-only logical residency mask for Head 1 routing (zero physical I/O dependency)."""
        return self.logical_resident[lid].copy()

    def get_logical_slot_table(self, lid: int) -> np.ndarray:
        """Return int32 logical slot table (>=0 resident, -1 cold) for Metal/NumPy routers."""
        return self.logical_slot_table[lid].copy()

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
        self,
        dst_lid: int,
        candidate_scores: Sequence[Tuple[float, int]],
        *,
        now_ms: float = 0.0,
        ssd_fetch_ms: float = 3.0,
        pinned: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Deterministically admit up to `max_logical_prefetch_admit` cold predictions into `dst_lid`.

        Tie-breaking is strictly `(-round(score, 6), expert_id)` so physical I/O timing
        never alters which experts enter `R_logical[dst_lid]`.
        """
        if dst_lid < 0 or dst_lid >= self.n_layers:
            return []
        limit = int(self.cfg.max_logical_prefetch_admit)
        if limit <= 0:
            return []
        pin_set = set(int(e) for e in (pinned or ()))
        ordered = sorted(
            ((float(sc), int(e)) for sc, e in candidate_scores if 0 <= int(e) < self.n_experts),
            key=lambda pair: (-round(pair[0], 6), pair[1]),
        )
        admitted: List[int] = []
        for _, e in ordered:
            if len(admitted) >= limit:
                break
            if self.logical_resident[dst_lid][e]:
                continue
            if self._admit_logical(
                dst_lid,
                e,
                pin_set | set(admitted),
                is_prefetch=True,
                ready_at_ms=now_ms + ssd_fetch_ms,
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

        Returns `(logical_misses, physical_stall_ms)`. Logical cache updates depend ONLY
        on the sorted unique expert IDs — completely invariant to `now_ms` and `ssd_fetch_ms`.
        """
        self.step += 1
        self.logical_freq[lid] *= float(self.cfg.decay)

        uniq = sorted(set(int(e) for e in routed_experts if 0 <= int(e) < self.n_experts))
        pin_set = set(uniq)
        misses = 0
        stall_ms = 0.0

        for e in uniq:
            if self.logical_resident[lid][e]:
                self.stats.logical_hits += 1
                self.logical_freq[lid][e] += 1.0
                self.logical_last_used[lid][e] = self.step
                ready_at = self.physical_ready_at_ms[lid].get(e, 0.0)
                if ready_at > now_ms:
                    wait = ready_at - now_ms
                    stall_ms = max(stall_ms, wait)
                    self.stats.physical_wait_stalls += 1
                else:
                    self.stats.physical_ready_on_time += 1
            else:
                misses += 1
                self.stats.logical_misses += 1
                stall_ms += float(ssd_fetch_ms)
                self._admit_logical(
                    lid,
                    e,
                    pin_set,
                    is_prefetch=False,
                    ready_at_ms=now_ms + ssd_fetch_ms,
                )

        self.stats.total_stall_ms += stall_ms
        return misses, stall_ms

    def state_digest(self) -> Tuple[Tuple[int, ...], ...]:
        """Canonical immutable digest of logical cache across all layers for exact parity tests."""
        return tuple(tuple(sorted(self._slot_to_expert[lid])) for lid in range(self.n_layers))
