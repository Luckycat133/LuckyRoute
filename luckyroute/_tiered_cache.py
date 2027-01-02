from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from luckyroute._tiered_types import TIER_COLD_SSD, TIER_HOT_4BIT, TIER_WARM_2BIT


@dataclass
class TierTransitionStats:
    hits_tier0: int = 0; hits_tier1: int = 0; misses_tier2_ssd: int = 0
    promotions_t2_to_t1: int = 0; promotions_t1_to_t0: int = 0; promotions_t2_to_t0: int = 0
    demotions_t0_to_t1: int = 0; demotions_t1_to_t2: int = 0


class ThreeTierExpertCache:
    def __init__(self, n_layers: int, n_experts: int, cap_4bit: Sequence[int], cap_2bit: Sequence[int], bytes_per_expert_4bit: int, bytes_per_expert_2bit: int, ram_budget_bytes: int, fast_decay: float = 0.90, slow_decay: float = 0.992, fast_weight: float = 0.65, promote_hysteresis: float = 1.12, initial_rank_orders: Optional[Sequence[np.ndarray]] = None) -> None:
        self.n_layers, self.n_experts = int(n_layers), int(n_experts)
        self.cap_4bit, self.cap_2bit = [int(c) for c in cap_4bit], [int(c) for c in cap_2bit]
        self.b4, self.b2, self.ram_budget_bytes = int(bytes_per_expert_4bit), int(bytes_per_expert_2bit), int(ram_budget_bytes)
        self.fast_decay, self.slow_decay, self.fast_weight, self.promote_hysteresis = float(fast_decay), float(slow_decay), float(fast_weight), float(promote_hysteresis)
        if len(self.cap_4bit) != self.n_layers or len(self.cap_2bit) != self.n_layers: raise ValueError("Invalid capacities length")
        for lid in range(self.n_layers):
            if self.cap_4bit[lid] < 0 or self.cap_2bit[lid] < 0 or (self.cap_4bit[lid] + self.cap_2bit[lid]) > self.n_experts: raise ValueError(f"Invalid tier capacities at layer {lid}")
        if self.target_bytes > self.ram_budget_bytes: raise ValueError("Target bytes exceed ram_budget_bytes")
        shape = (self.n_layers, self.n_experts)
        self.tier_map = np.full(shape, TIER_COLD_SSD, dtype=np.uint8)
        self.fast_ema, self.slow_ema = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
        self.step, self.stats = 0, TierTransitionStats()
        for lid in range(self.n_layers):
            order = np.arange(self.n_experts, dtype=np.int64) if initial_rank_orders is None else np.asarray(initial_rank_orders[lid], dtype=np.int64)
            c4, c2 = self.cap_4bit[lid], self.cap_2bit[lid]
            if c4 > 0: self.tier_map[lid, order[:c4]] = np.uint8(TIER_HOT_4BIT)
            if c2 > 0: self.tier_map[lid, order[c4 : c4 + c2]] = np.uint8(TIER_WARM_2BIT)
            priors = np.linspace(1.0, 0.05, self.n_experts, dtype=np.float64) * 0.5
            self.fast_ema[lid, order] = priors; self.slow_ema[lid, order] = priors

    @property
    def target_bytes(self) -> int: return int(sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(self.cap_4bit, self.cap_2bit)))

    @property
    def live_bytes(self) -> int: return int(np.sum(self.tier_map == np.uint8(TIER_HOT_4BIT))) * self.b4 + int(np.sum(self.tier_map == np.uint8(TIER_WARM_2BIT))) * self.b2

    def priorities(self, layer_idx: int) -> np.ndarray: return self.fast_weight * self.fast_ema[layer_idx] + (1.0 - self.fast_weight) * self.slow_ema[layer_idx]

    def _lowest_in_tier(self, layer_idx: int, tier: int, exclude: Optional[set[int]] = None) -> Optional[int]:
        cands = [int(c) for c in np.flatnonzero(self.tier_map[layer_idx] == np.uint8(tier)) if not exclude or int(c) not in exclude]
        if not cands: return None
        scores = self.priorities(layer_idx)
        return min(cands, key=lambda c: (float(scores[c]), c))

    def observe_activations(self, layer_idx: int, expert_ids: Sequence[int]) -> dict[str, int]:
        lid = int(layer_idx); self.step += 1
        self.fast_ema[lid] *= self.fast_decay; self.slow_ema[lid] *= self.slow_decay
        uniq = sorted({int(e) for e in expert_ids})
        for e in uniq: self.fast_ema[lid, e] += 1.0 - self.fast_decay; self.slow_ema[lid, e] += 1.0 - self.fast_decay
        step_t0 = step_t1 = step_t2 = 0; prot, scores, h = set(uniq), self.priorities(lid), self.promote_hysteresis
        for e in uniq:
            tm, c4, c2 = self.tier_map[lid], self.cap_4bit[lid], self.cap_2bit[lid]
            cur = int(tm[e])
            if cur == TIER_HOT_4BIT: step_t0 += 1; self.stats.hits_tier0 += 1
            elif cur == TIER_WARM_2BIT:
                step_t1 += 1; self.stats.hits_tier1 += 1
                if c4 > 0:
                    if int(np.sum(tm == np.uint8(TIER_HOT_4BIT))) < c4: tm[e] = np.uint8(TIER_HOT_4BIT); self.stats.promotions_t1_to_t0 += 1
                    else:
                        v0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=prot)
                        if v0 is not None and scores[e] > h * scores[v0]: tm[e] = np.uint8(TIER_HOT_4BIT); tm[v0] = np.uint8(TIER_WARM_2BIT); self.stats.promotions_t1_to_t0 += 1; self.stats.demotions_t0_to_t1 += 1
            else:
                step_t2 += 1; self.stats.misses_tier2_ssd += 1
                n4, n2 = int(np.sum(tm == np.uint8(TIER_HOT_4BIT))), int(np.sum(tm == np.uint8(TIER_WARM_2BIT)))
                if n4 < c4: tm[e] = np.uint8(TIER_HOT_4BIT); self.stats.promotions_t2_to_t0 += 1
                elif n2 < c2: tm[e] = np.uint8(TIER_WARM_2BIT); self.stats.promotions_t2_to_t1 += 1
                elif c2 > 0:
                    v0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=prot) if c4 > 0 else None
                    v1 = self._lowest_in_tier(lid, TIER_WARM_2BIT, exclude=prot)
                    if v0 is not None and v1 is not None and scores[e] > (h ** 2) * scores[v0]:
                        tm[e] = np.uint8(TIER_HOT_4BIT); tm[v0] = np.uint8(TIER_WARM_2BIT); tm[v1] = np.uint8(TIER_COLD_SSD)
                        self.stats.promotions_t2_to_t0 += 1; self.stats.demotions_t0_to_t1 += 1; self.stats.demotions_t1_to_t2 += 1
                    elif v1 is not None and scores[e] > h * scores[v1]:
                        tm[e] = np.uint8(TIER_WARM_2BIT); tm[v1] = np.uint8(TIER_COLD_SSD); self.stats.promotions_t2_to_t1 += 1; self.stats.demotions_t1_to_t2 += 1
                elif c4 > 0:
                    v0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=prot)
                    if v0 is not None and scores[e] > h * scores[v0]: tm[e] = np.uint8(TIER_HOT_4BIT); tm[v0] = np.uint8(TIER_COLD_SSD); self.stats.promotions_t2_to_t0 += 1; self.stats.demotions_t0_to_t1 += 1
        return {"tier0": step_t0, "tier1": step_t1, "tier2_ssd": step_t2}

    def resize_tiers(self, new_cap_4bit: Sequence[int], new_cap_2bit: Sequence[int]) -> None:
        c4_new, c2_new = [int(c) for c in new_cap_4bit], [int(c) for c in new_cap_2bit]
        if len(c4_new) != self.n_layers or len(c2_new) != self.n_layers: raise ValueError("Resized capacity lists must match n_layers")
        if sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(c4_new, c2_new)) > self.ram_budget_bytes: raise ValueError("Resized byte footprint exceeds ram_budget_bytes")
        self.cap_4bit, self.cap_2bit = c4_new, c2_new
        for lid in range(self.n_layers):
            order = np.argsort(-self.priorities(lid), kind="mergesort")
            self.tier_map[lid, :] = np.uint8(TIER_COLD_SSD)
            if c4_new[lid] > 0: self.tier_map[lid, order[: c4_new[lid]]] = np.uint8(TIER_HOT_4BIT)
            if c2_new[lid] > 0: self.tier_map[lid, order[c4_new[lid] : c4_new[lid] + c2_new[lid]]] = np.uint8(TIER_WARM_2BIT)
        assert self.live_bytes <= self.ram_budget_bytes
