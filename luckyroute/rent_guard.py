"""Causal CPU occupancy-rent policy over the public IntervalGuard interface."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from . import interval_guard, victim_order

BASELINE_PREMIUM = victim_order.PREMIUM
WIDTH = victim_order.WIDTH
MAX_LIFETIME = 16
OCCUPANCY_LIFETIME = 2
MODES = ("full", "occupancy_only", "fixed")


@dataclass(frozen=True)
class RentVisit:
    visit: interval_guard.Visit
    surcharge: int
    effective_ranks: dict[int, int]
    rank_gaps: int
    post_occupancy: int
    mode: str


def _ids(values) -> frozenset[int]:
    if not isinstance(values, Collection) or isinstance(values, (str, bytes, Mapping)):
        raise ValueError("expected a collection of distinct nonnegative integer IDs")
    items = tuple(values)
    if any(type(e) is not int or e < 0 for e in items) or len(set(items)) != len(items):
        raise ValueError("expected distinct nonnegative integer IDs")
    return frozenset(items)


def _shortlist(values, survivors: frozenset[int]) -> tuple[int, int, int, int]:
    if not isinstance(values, (tuple, list)) or len(values) != WIDTH:
        raise ValueError(f"expected {WIDTH} ordered reference survivors")
    if (any(type(e) is not int or e < 0 for e in values)
            or len(set(values)) != WIDTH or not set(values) <= survivors):
        raise ValueError("expected distinct true reference survivors")
    return (values[0], values[1], values[2], values[3])


def _priors(values, required: frozenset[int]) -> list[int]:
    if (not isinstance(values, (tuple, list))
            or any(type(v) is not int or v < 0 for v in values)
            or (required and max(required) >= len(values))):
        raise ValueError("expected nonnegative integer forecast values covering all candidates")
    return list(values)


class RentGuard:
    """Occupancy- and lifetime-aware displacement pricing over IntervalGuard."""

    def __init__(self, initial, caps, limit, *, mode: str = "full") -> None:
        if type(mode) is not str or mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not isinstance(initial, (list, tuple)) or not isinstance(caps, (list, tuple)):
            raise ValueError("expected initial caches and layer capacities as sequences")
        if len(initial) != len(caps):
            raise ValueError("initial caches and layer capacities must have equal length")
        init_sets = [_ids(layer_ids) for layer_ids in initial]
        self._guard = interval_guard.IntervalGuard(init_sets, caps, limit)
        self._caps = tuple(caps)
        self._limit = limit
        self._mode = mode
        self._visits = [0] * len(self._caps)
        self._evictions = [0] * len(self._caps)
        self._excess = 0
        self._displaced = 0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def limit(self) -> int:
        return self._limit

    def caches(self, layer: int):
        if type(layer) is not int or not 0 <= layer < len(self._caps):
            raise ValueError("invalid layer index")
        return self._guard.caches(layer)

    def visit(self, layer: int, demand, reference_victims, *,
              prior_values, reference_survivors) -> RentVisit:
        actual, ref = self.caches(layer)
        cap = self._caps[layer]
        demand_set = _ids(demand)
        victims_set = _ids(reference_victims)
        if (not demand_set or len(demand_set) > cap or not victims_set <= ref - demand_set
                or len(victims_set) != max(0, len(ref) + len(demand_set - ref) - cap)):
            raise ValueError("infeasible reference eviction or demand")

        true_survivors = ref - demand_set - victims_set
        shortlist = _shortlist(reference_survivors, true_survivors)
        values = _priors(prior_values, (actual - demand_set) | true_survivors)

        ref_post = true_survivors | demand_set
        excess_post = max(0, self._excess + len(demand_set - actual) - len(demand_set - ref))
        mandatory = self._displaced - len(ref - actual) + len(ref_post - (actual | demand_set))
        post_pressure = max(0, excess_post + mandatory)

        live_inside = actual & true_survivors
        eff_ranks: dict[int, int] = {}
        gaps = 0
        for item in shortlist:
            if item in live_inside:
                eff_ranks[item] = len(eff_ranks) + 1
            else:
                gaps += 1

        applied_surcharge = 0
        if self._mode != "fixed" and self._limit > 0:
            clamped = min(post_pressure, self._limit)
            visits, evictions = self._visits[layer], self._evictions[layer]
            denom = WIDTH * WIDTH * self._limit
            for e in live_inside:
                if self._mode == "occupancy_only":
                    life = OCCUPANCY_LIFETIME
                else:
                    steps = eff_ranks.get(e, WIDTH + 1) + gaps
                    raw = steps if evictions == 0 else (steps * visits + evictions - 1) // evictions
                    life = min(MAX_LIFETIME, raw)
                surcharge = (BASELINE_PREMIUM * clamped * life) // denom
                values[e] += surcharge
                applied_surcharge = max(applied_surcharge, surcharge)

        result = self._guard.visit(layer, demand_set, victims_set,
                                   values=values, premium=BASELINE_PREMIUM)
        self._visits[layer] += 1
        self._evictions[layer] += len(victims_set)
        self._excess, self._displaced = result.excess, result.displaced
        return RentVisit(result, applied_surcharge, eff_ranks, gaps, post_pressure, self._mode)
