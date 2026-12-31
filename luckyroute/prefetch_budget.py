"""A serialized, one-layer-ahead prefetch budget for unit-size experts.

The caller supplies distinct, nonresident candidates and actual demand
misses against a cache that speculative transfers never modify. Each
useful staged item replaces exactly one demand transfer. No early credit
for predicted work or for demand that has yet to be served.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import Iterable, Optional

import numpy as np


def _ids(values: Iterable[int]) -> tuple[int, ...]:
    ids = tuple(values)
    if (any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("expected distinct nonnegative expert IDs")
    return tuple(map(int, ids))


@dataclass(frozen=True, eq=False)
class Reservation:
    experts: tuple[int, ...]


@dataclass(frozen=True)
class Cost:
    demand: int
    covered: int
    wasted: int

    @property
    def exposed(self) -> int:
        return self.demand - self.covered

    @property
    def total(self) -> int:
        return self.demand + self.wasted


class StagingBudget:
    """Reserve before dispatch, settle at demand, charge aborts in full.

    Use a single owner. Always settle a ticket (even an empty one) or
    cancel it before the next reservation. The bound applies to counts
    of transfers, independent of the prediction rule and outcomes.
    """

    def __init__(self, slots: int, rate: Fraction):
        if type(slots) is not int or slots < 0:
            raise ValueError("expected a nonnegative integer staging capacity")
        if not isinstance(rate, Fraction) or rate < 0:
            raise ValueError("use an exact nonnegative Fraction for the waste rate")
        self._slots = slots
        self._p, self._q = int(rate.numerator), int(rate.denominator)
        self._ticket: Optional[Reservation] = None
        self._demand = self._covered = self._wasted = 0

    @property
    def available(self) -> int:
        held = 0 if self._ticket is None else len(self._ticket.experts)
        return self._demand * self._p // self._q - self._wasted - held

    @property
    def settled(self) -> Cost:
        return Cost(self._demand, self._covered, self._wasted)

    def reserve(self, ranked: Iterable[int]) -> Reservation:
        if self._ticket is not None:
            raise RuntimeError("an earlier reservation is still open")
        ticket = Reservation(_ids(ranked)[:min(self._slots, self.available)])
        self._ticket = ticket
        return ticket

    def settle(self, ticket: Reservation, demand_misses: Iterable[int]) -> Cost:
        if self._ticket is None or ticket is not self._ticket:
            raise ValueError("stale or foreign reservation")
        need = _ids(demand_misses)
        hits = len(set(need).intersection(ticket.experts))
        row = Cost(len(need), hits, len(ticket.experts) - hits)
        self._demand += row.demand
        self._covered += row.covered
        self._wasted += row.wasted
        self._ticket = None
        return row

    def cancel(self, ticket: Reservation) -> Cost:
        return self.settle(ticket, ())


def lfu_residents(demand: np.ndarray, initial: np.ndarray, decay: float = .96) -> np.ndarray:
    """Resident sets immediately before each mandatory admission, LFU ties by age then ID."""
    if (not isinstance(demand, np.ndarray) or demand.dtype != np.bool_ or demand.ndim != 3
            or not all(demand.shape) or not isinstance(initial, np.ndarray)
            or initial.dtype != np.bool_ or initial.shape != demand.shape[1:]
            or type(decay) not in (float, int) or not 0 < decay <= 1):
        raise ValueError("invalid demand, initial cache or decay")
    caps = initial.sum(axis=1)
    if np.any(caps == 0) or np.any(demand.sum(axis=2) > caps):
        raise ValueError("each layer must fit its whole block")
    before = np.empty_like(demand)
    cache = initial.copy()
    frequency = initial.astype(np.float64)
    age = np.full(initial.shape, -1, dtype=np.int64)
    layers = np.arange(len(initial))[:, None]
    rank = np.arange(initial.shape[1])
    for t, need in enumerate(demand):
        before[t] = cache
        missing = need & ~cache
        frequency *= decay
        order = np.lexsort((age, frequency, need | ~cache), axis=1)
        cache[layers, order] &= rank >= missing.sum(axis=1)[:, None]
        cache |= need
        frequency[missing] = 0.
        frequency[need] += 1.
        age[need] = t
    return before


def history_scores(demand: np.ndarray, window: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Recent frequency and upstream-conditioned votes, for each target layer > 0.

    Previous blocks contribute downstream sets. Jaccard weights compare
    their upstream demand to THIS block's already observed upstream demand.
    No score depends on current or future downstream observations.
    """
    if (type(window) is not int or not 1 <= window <= 65535 or not isinstance(demand, np.ndarray)
            or demand.dtype != np.bool_ or demand.ndim != 3 or not all(demand.shape)
            or demand.shape[1] < 2):
        raise ValueError("expected a positive window <= 65535 and boolean [blocks, layers>=2, experts]")
    recent = np.zeros(demand[:, 1:].shape, dtype=np.int32)
    weighted = np.zeros_like(recent)
    for t in range(1, len(demand)):
        past = demand[max(0, t-window):t]
        up, down = past[:, :-1], past[:, 1:]
        query = demand[t, :-1]
        both = (up & query).sum(axis=-1)
        either = (up | query).sum(axis=-1)
        weight = (256 * both // np.maximum(either, 1)).astype(np.int32)
        recent[t] = down.sum(axis=0)
        weighted[t] = np.einsum("bl,ble->le", weight, down, dtype=np.int32)
    return recent, weighted

