from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from luckyroute._tiered_types import (
    TIER_COLD_SSD,
    TIER_HOT_4BIT,
    TIER_WARM_2BIT,
)

# ---------------------------------------------------------------------------
# 3. Online 3-Tier Promotion / Demotion Cache Manager
# ---------------------------------------------------------------------------


@dataclass
class TierTransitionStats:
    """Cumulative online transition counters across Tier 0, Tier 1, and Tier 2."""

    hits_tier0: int = 0
    hits_tier1: int = 0
    misses_tier2_ssd: int = 0
    promotions_t2_to_t1: int = 0
    promotions_t1_to_t0: int = 0
    promotions_t2_to_t0: int = 0
    demotions_t0_to_t1: int = 0
    demotions_t1_to_t2: int = 0


class ThreeTierExpertCache:
    """Exact-byte-budget online 3-tier cache managing Tier 0 / Tier 1 / Tier 2 residency.

    Maintains dual-timescale LRFU activation priorities per expert and executes
    hysteresis-guarded cascade promotions & demotions:
      - Cold SSD hit (Tier 2) -> promotes into Tier 1 (2-bit Warm RAM) by evicting
        lowest-priority Tier-1 victim to Tier 2 (or into Tier 0 via 3-tier cascade
        when Tier 1 is empty or the expert's score exceeds the Tier-0 floor by
        ``promote_hysteresis``).
      - Warm 2-bit hit (Tier 1) -> promotes into Tier 0 (4-bit Hot RAM) when its
        LRFU score exceeds the lowest-priority Tier-0 expert by ``promote_hysteresis``,
        demoting that Tier-0 victim into Tier 1 (keeping it warm in RAM!).
      - Live ``resize_tiers`` supports dynamic capacity shifts from
        ``TieredPrecisionAllocator`` while strictly preserving exact byte budget.
    """

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        cap_4bit: Sequence[int],
        cap_2bit: Sequence[int],
        bytes_per_expert_4bit: int,
        bytes_per_expert_2bit: int,
        ram_budget_bytes: int,
        fast_decay: float = 0.90,
        slow_decay: float = 0.992,
        fast_weight: float = 0.65,
        promote_hysteresis: float = 1.12,
        initial_rank_orders: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.cap_4bit = [int(c) for c in cap_4bit]
        self.cap_2bit = [int(c) for c in cap_2bit]
        self.b4 = int(bytes_per_expert_4bit)
        self.b2 = int(bytes_per_expert_2bit)
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.fast_decay = float(fast_decay)
        self.slow_decay = float(slow_decay)
        self.fast_weight = float(fast_weight)
        self.promote_hysteresis = float(promote_hysteresis)

        if len(self.cap_4bit) != self.n_layers or len(self.cap_2bit) != self.n_layers:
            raise ValueError("cap_4bit and cap_2bit lengths must equal n_layers")
        for lid in range(self.n_layers):
            if self.cap_4bit[lid] < 0 or self.cap_2bit[lid] < 0 or (self.cap_4bit[lid] + self.cap_2bit[lid]) > self.n_experts:
                raise ValueError(f"Invalid tier capacities at layer {lid}: ({self.cap_4bit[lid]}, {self.cap_2bit[lid]})")
        if self.target_bytes > self.ram_budget_bytes:
            raise ValueError(f"Target bytes {self.target_bytes} exceed ram_budget_bytes {self.ram_budget_bytes}")

        self.tier_map = np.full((self.n_layers, self.n_experts), TIER_COLD_SSD, dtype=np.uint8)
        self.fast_ema = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.slow_ema = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.step = 0
        self.stats = TierTransitionStats()

        for lid in range(self.n_layers):
            order = (
                np.arange(self.n_experts, dtype=np.int64)
                if initial_rank_orders is None
                else np.asarray(initial_rank_orders[lid], dtype=np.int64)
            )
            c4 = self.cap_4bit[lid]
            c2 = self.cap_2bit[lid]
            if c4 > 0:
                self.tier_map[lid, order[:c4]] = np.uint8(TIER_HOT_4BIT)
            if c2 > 0:
                self.tier_map[lid, order[c4 : c4 + c2]] = np.uint8(TIER_WARM_2BIT)
            # Seed gentle monotone initial priors aligned with initial placement
            priors = np.linspace(1.0, 0.05, self.n_experts, dtype=np.float64)
            self.fast_ema[lid, order] = priors * 0.5
            self.slow_ema[lid, order] = priors * 0.5

    @property
    def target_bytes(self) -> int:
        return int(sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(self.cap_4bit, self.cap_2bit)))

    @property
    def live_bytes(self) -> int:
        n4 = int(np.sum(self.tier_map == np.uint8(TIER_HOT_4BIT)))
        n2 = int(np.sum(self.tier_map == np.uint8(TIER_WARM_2BIT)))
        return n4 * self.b4 + n2 * self.b2

    def priorities(self, layer_idx: int) -> np.ndarray:
        return self.fast_weight * self.fast_ema[layer_idx] + (1.0 - self.fast_weight) * self.slow_ema[layer_idx]

    def _lowest_in_tier(self, layer_idx: int, tier: int, exclude: Optional[set[int]] = None) -> Optional[int]:
        mask = self.tier_map[layer_idx] == np.uint8(tier)
        if not bool(np.any(mask)):
            return None
        scores = self.priorities(layer_idx)
        candidates = np.flatnonzero(mask)
        if exclude:
            candidates = np.array([int(c) for c in candidates if int(c) not in exclude], dtype=np.int64)
            if candidates.size == 0:
                return None
        return int(candidates[int(np.argmin(scores[candidates]))])

    def observe_activations(self, layer_idx: int, expert_ids: Sequence[int]) -> Dict[str, int]:
        """Record selected experts for one token/batch at ``layer_idx`` and apply transitions."""
        lid = int(layer_idx)
        self.step += 1
        self.fast_ema[lid] *= self.fast_decay
        self.slow_ema[lid] *= self.slow_decay

        unique_ids = sorted(set(int(e) for e in expert_ids))
        for e in unique_ids:
            self.fast_ema[lid, e] += 1.0 - self.fast_decay
            self.slow_ema[lid, e] += 1.0 - self.slow_decay

        step_t0 = 0
        step_t1 = 0
        step_t2 = 0
        protected = set(unique_ids)
        scores = self.priorities(lid)

        for e in unique_ids:
            cur_tier = int(self.tier_map[lid, e])
            if cur_tier == TIER_HOT_4BIT:
                step_t0 += 1
                self.stats.hits_tier0 += 1
                continue

            if cur_tier == TIER_WARM_2BIT:
                step_t1 += 1
                self.stats.hits_tier1 += 1
                # Consider promoting Tier 1 -> Tier 0 (swap with lowest-priority Tier-0 victim)
                if self.cap_4bit[lid] > 0:
                    cur_n4 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_HOT_4BIT)))
                    if cur_n4 < self.cap_4bit[lid]:
                        self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                        self.stats.promotions_t1_to_t0 += 1
                    else:
                        victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected)
                        if victim0 is not None and scores[e] > self.promote_hysteresis * scores[victim0]:
                            self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                            self.tier_map[lid, victim0] = np.uint8(TIER_WARM_2BIT)
                            self.stats.promotions_t1_to_t0 += 1
                            self.stats.demotions_t0_to_t1 += 1
                continue

            # cur_tier == TIER_COLD_SSD
            step_t2 += 1
            self.stats.misses_tier2_ssd += 1
            c4 = self.cap_4bit[lid]
            c2 = self.cap_2bit[lid]
            cur_n4 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_HOT_4BIT)))
            cur_n2 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_WARM_2BIT)))

            # Path A: If Tier 0 has free slot, place directly in Tier 0
            if cur_n4 < c4:
                self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                self.stats.promotions_t2_to_t0 += 1
            # Path B: If Tier 1 has free slot, place in Tier 1 (2-bit Warm RAM)
            elif cur_n2 < c2:
                self.tier_map[lid, e] = np.uint8(TIER_WARM_2BIT)
                self.stats.promotions_t2_to_t1 += 1
            # Path C: Tier 1 exists and is full -> check cascade T2->T0 or T2->T1
            elif c2 > 0:
                victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected) if c4 > 0 else None
                victim1 = self._lowest_in_tier(lid, TIER_WARM_2BIT, exclude=protected)
                if (
                    victim0 is not None
                    and victim1 is not None
                    and scores[e] > (self.promote_hysteresis ** 2) * scores[victim0]
                ):
                    # 3-tier cascade: e -> T0, victim0 -> T1, victim1 -> T2 (0 net byte delta!)
                    self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                    self.tier_map[lid, victim0] = np.uint8(TIER_WARM_2BIT)
                    self.tier_map[lid, victim1] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t0 += 1
                    self.stats.demotions_t0_to_t1 += 1
                    self.stats.demotions_t1_to_t2 += 1
                elif victim1 is not None and scores[e] > self.promote_hysteresis * scores[victim1]:
                    self.tier_map[lid, e] = np.uint8(TIER_WARM_2BIT)
                    self.tier_map[lid, victim1] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t1 += 1
                    self.stats.demotions_t1_to_t2 += 1
            # Path D: Pure 2-tier layer (c2 == 0, c4 > 0) -> standard T2->T0 replacement
            elif c4 > 0:
                victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected)
                if victim0 is not None and scores[e] > self.promote_hysteresis * scores[victim0]:
                    self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                    self.tier_map[lid, victim0] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t0 += 1
                    self.stats.demotions_t0_to_t1 += 1  # Tracked via eviction from T0

        return {"tier0": step_t0, "tier1": step_t1, "tier2_ssd": step_t2}

    def resize_tiers(self, new_cap_4bit: Sequence[int], new_cap_2bit: Sequence[int]) -> None:
        """Dynamically resize per-layer ``(C_{L,4}, C_{L,2})`` while conserving byte budget."""
        c4_new = [int(c) for c in new_cap_4bit]
        c2_new = [int(c) for c in new_cap_2bit]
        if len(c4_new) != self.n_layers or len(c2_new) != self.n_layers:
            raise ValueError("Resized capacity lists must match n_layers")
        req_bytes = sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(c4_new, c2_new))
        if req_bytes > self.ram_budget_bytes:
            raise ValueError(f"Resized byte footprint {req_bytes} exceeds ram_budget_bytes {self.ram_budget_bytes}")

        self.cap_4bit = c4_new
        self.cap_2bit = c2_new
        for lid in range(self.n_layers):
            scores = self.priorities(lid)
            order = np.argsort(-scores, kind="mergesort")
            self.tier_map[lid, :] = np.uint8(TIER_COLD_SSD)
            if c4_new[lid] > 0:
                self.tier_map[lid, order[: c4_new[lid]]] = np.uint8(TIER_HOT_4BIT)
            if c2_new[lid] > 0:
                self.tier_map[lid, order[c4_new[lid] : c4_new[lid] + c2_new[lid]]] = np.uint8(TIER_WARM_2BIT)
        assert self.live_bytes <= self.ram_budget_bytes

