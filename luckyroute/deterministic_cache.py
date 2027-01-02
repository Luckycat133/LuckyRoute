"""CPU model of logical admission and asynchronous readiness."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

def _is_strict_int(v: object) -> bool: return isinstance(v, (int, np.integer)) and not isinstance(v, bool)
def _is_finite(v: object) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)): return False
    try: return math.isfinite(float(v))
    except OverflowError: return False
def _index(v, stop, label):
    if not _is_strict_int(v) or not 0 <= v < stop: raise ValueError(f"invalid {label} index {v!r}")
    return int(v)
def _times(now, fetch):
    if not _is_finite(now) or not _is_finite(fetch) or min(now, fetch) < 0: raise ValueError("expected finite nonnegative times")
    if not math.isfinite(float(now) + float(fetch)): raise ValueError("completion time overflow")
    return float(now), float(fetch)
def _seq(items): return items.ndim > 0 if isinstance(items, np.ndarray) else isinstance(items, Sequence) and not isinstance(items, (str, bytes))

@dataclass(frozen=True)
class DeterministicCacheConfig:
    n_layers: int; n_experts: int; capacities: Tuple[int, ...]; max_logical_prefetch_admit: int = 3; decay: float = 0.96; eviction_policy: str = "lfu"
    def __post_init__(self) -> None:
        if not _is_strict_int(self.n_layers) or int(self.n_layers) <= 0: raise ValueError("n_layers must be positive")
        if not _is_strict_int(self.n_experts) or int(self.n_experts) <= 0: raise ValueError("n_experts must be positive")
        nl, ne = int(self.n_layers), int(self.n_experts)
        if not _seq(self.capacities) or len(self.capacities) != nl: raise ValueError("capacities length mismatch")
        if any(not _is_strict_int(c) or not 1 <= int(c) <= ne for c in self.capacities): raise ValueError("invalid capacity")
        caps = [int(c) for c in self.capacities]
        if not _is_strict_int(self.max_logical_prefetch_admit) or int(self.max_logical_prefetch_admit) < 0: raise ValueError("invalid prefetch limit")
        if not _is_finite(self.decay) or not 0.0 < float(self.decay) <= 1.0: raise ValueError("invalid decay")
        if self.eviction_policy not in ("lfu", "lru"): raise ValueError("invalid eviction_policy")
        object.__setattr__(self, "n_layers", nl); object.__setattr__(self, "n_experts", ne); object.__setattr__(self, "capacities", tuple(caps))
        object.__setattr__(self, "max_logical_prefetch_admit", int(self.max_logical_prefetch_admit)); object.__setattr__(self, "decay", float(self.decay))

@dataclass
class PhysicalOverlapStats:
    logical_hits: int = 0; logical_misses: int = 0; prefetch_admitted: int = 0
    physical_ready_on_time: int = 0; physical_wait_stalls: int = 0; total_stall_ms: float = 0.0

class DeterministicLogicalSlotCache:
    def __init__(self, cfg: DeterministicCacheConfig, initial_hot: Optional[Sequence[Sequence[int]]] = None):
        if not isinstance(cfg, DeterministicCacheConfig): raise TypeError("cfg must be DeterministicCacheConfig")
        self.cfg, self.n_layers, self.n_experts, self.step = cfg, int(cfg.n_layers), int(cfg.n_experts), 0
        self.logical_resident = [np.zeros(self.n_experts, dtype=bool) for _ in range(self.n_layers)]
        self.logical_slot_table = [np.full(self.n_experts, -1, dtype=np.int32) for _ in range(self.n_layers)]
        self.logical_freq = [np.zeros(self.n_experts, dtype=np.float64) for _ in range(self.n_layers)]
        self.logical_last_used = [np.full(self.n_experts, -1, dtype=np.int64) for _ in range(self.n_layers)]
        self._slot_to_expert: List[List[int]] = []; self.physical_ready_at_ms: List[Dict[int, float]] = [{} for _ in range(self.n_layers)]
        self.stats = PhysicalOverlapStats()
        ih = () if initial_hot is None else initial_hot
        if not _seq(ih) or len(ih) > self.n_layers: raise ValueError("invalid initial_hot")
        for lid, cap in enumerate(cfg.capacities):
            ids = ih[lid] if lid < len(ih) else ()
            if not _seq(ids) or len(ids) > cap: raise ValueError("invalid initial list")
            init_ids = [_index(i, self.n_experts, "expert") for i in ids]
            if len(set(init_ids)) != len(init_ids): raise ValueError("duplicate initial expert")
            seen = set(init_ids)
            for e in range(self.n_experts):
                if len(init_ids) >= cap: break
                if e not in seen: init_ids.append(e); seen.add(e)
            self._slot_to_expert.append(list(init_ids))
            for slot_idx, e in enumerate(init_ids):
                self.logical_resident[lid][e] = True; self.logical_slot_table[lid][e] = np.int32(slot_idx)
                self.logical_freq[lid][e] = 1.0; self.logical_last_used[lid][e] = 0; self.physical_ready_at_ms[lid][e] = 0.0
    def get_logical_mask(self, lid: int) -> np.ndarray: return self.logical_resident[_index(lid, self.n_layers, "layer")].copy()
    def get_logical_slot_table(self, lid: int) -> np.ndarray: return self.logical_slot_table[_index(lid, self.n_layers, "layer")].copy()
    def _pick_deterministic_victim(self, lid: int, pinned: set[int]) -> int:
        best_slot, best_key, freq, last, use_lru = -1, None, self.logical_freq[lid], self.logical_last_used[lid], self.cfg.eviction_policy == "lru"
        for s, e in enumerate(self._slot_to_expert[lid]):
            if e in pinned: continue
            key = (float(last[e]) if use_lru else float(freq[e]), int(last[e]), int(e))
            if best_key is None or key < best_key: best_key, best_slot = key, s
        return best_slot
    def _admit_logical(self, lid: int, expert_id: int, pinned: set[int], *, is_prefetch: bool, ready_at_ms: float) -> bool:
        if self.logical_resident[lid][expert_id] or not self._slot_to_expert[lid]: return False
        v = self._pick_deterministic_victim(lid, pinned)
        if v < 0: return False
        old_e = self._slot_to_expert[lid][v]
        self.logical_resident[lid][old_e] = False; self.logical_slot_table[lid][old_e] = np.int32(-1); self.physical_ready_at_ms[lid].pop(old_e, None)
        self._slot_to_expert[lid][v] = int(expert_id); self.logical_resident[lid][expert_id] = True; self.logical_slot_table[lid][expert_id] = np.int32(v)
        self.logical_freq[lid][expert_id] = 0.25 if is_prefetch else 1.0; self.logical_last_used[lid][expert_id] = self.step; self.physical_ready_at_ms[lid][expert_id] = float(ready_at_ms)
        if is_prefetch: self.stats.prefetch_admitted += 1
        return True
    def commit_deterministic_prefetch(self, dst_lid: int, candidate_scores: Sequence[Tuple[float, int]], *, now_ms: float = 0.0, ssd_fetch_ms: float = 3.0, pinned: Optional[Iterable[int]] = None) -> List[int]:
        dst, (now_v, fetch_v) = _index(dst_lid, self.n_layers, "layer"), _times(now_ms, ssd_fetch_ms)
        pin_set = {_index(p, self.n_experts, "expert") for p in (() if pinned is None else pinned)}
        parsed = [(float(p[0]), _index(p[1], self.n_experts, "expert")) for p in candidate_scores if _seq(p) and len(p) == 2 and _is_finite(p[0])]
        if len(parsed) != len(list(candidate_scores)): raise ValueError("expected (finite score, expert ID) pairs")
        admitted: List[int] = []
        for _, e in sorted(parsed, key=lambda pair: (-round(pair[0], 6), pair[1])):
            if len(admitted) >= self.cfg.max_logical_prefetch_admit: break
            if not self.logical_resident[dst][e] and self._admit_logical(dst, e, pin_set | set(admitted), is_prefetch=True, ready_at_ms=now_v + fetch_v): admitted.append(e)
        return admitted
    def execute_layer_access(self, lid: int, routed_experts: Sequence[int], *, now_ms: float = 0.0, ssd_fetch_ms: float = 3.0) -> Tuple[int, float]:
        layer_id, (now_v, fetch_v) = _index(lid, self.n_layers, "layer"), _times(now_ms, ssd_fetch_ms)
        pin_set = {_index(i, self.n_experts, "expert") for i in routed_experts}
        if len(pin_set) > self.cfg.capacities[layer_id]: raise ValueError("block demand exceeds layer capacity")
        uniq, ready = sorted(pin_set), self.physical_ready_at_ms[layer_id]
        misses = sum(not self.logical_resident[layer_id][e] for e in uniq)
        stall_ms = max(misses * fetch_v, max((ready.get(e, now_v) - now_v for e in uniq), default=0.0))
        if not math.isfinite(max(now_v, self.stats.total_stall_ms) + stall_ms): raise ValueError("stall accounting overflow")
        fetched = 0; self.step += 1; self.logical_freq[layer_id] *= float(self.cfg.decay)
        for e in uniq:
            if self.logical_resident[layer_id][e]:
                self.stats.logical_hits += 1; self.logical_freq[layer_id][e] += 1.0; self.logical_last_used[layer_id][e] = self.step
                if ready.get(e, now_v) > now_v: self.stats.physical_wait_stalls += 1
                else: self.stats.physical_ready_on_time += 1
            else:
                self.stats.logical_misses += 1; fetched += 1
                self._admit_logical(layer_id, e, pin_set, is_prefetch=False, ready_at_ms=now_v + fetched * fetch_v)
        self.stats.total_stall_ms += stall_ms; return misses, stall_ms
    def state_digest(self) -> Tuple[Tuple[int, ...], ...]: return tuple(tuple(sorted(self._slot_to_expert[lid])) for lid in range(self.n_layers))
