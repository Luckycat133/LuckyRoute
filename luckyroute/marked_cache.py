"""Random marking for the spare slots in a strictly restored LRU cache.

A sampled placement and its exact marginal law travel together. The law
requires a fixed sequence of demands and retained lengths independent of the
random choices. Counts from that law are *unconditional* on the sample.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import strict_cache
from .cache_restore import _stack


@dataclass(frozen=True, eq=False)
class MarkedState:
    order: np.ndarray
    capacity: np.ndarray
    slack: int
    marks: np.ndarray
    pool: np.ndarray

    @classmethod
    def start(cls, order, capacity, slack):
        """Mark the initial spare set. All layers use the same positive slack."""
        _stack(order)
        cap = np.asarray(capacity)
        if (type(slack) is not int or slack <= 0 or cap.shape != (len(order),)
                or cap.dtype.kind not in "iu" or np.any(cap <= slack) or np.any(cap > order.shape[1])):
            raise ValueError("expected positive slack smaller than every layer capacity")
        cap = cap.astype(np.int64)
        order = order.copy()
        marks = strict_cache._top(order, cap) & ~strict_cache._top(order, cap-slack)
        pool = np.zeros_like(marks)
        strict_cache._readonly(order, cap, marks, pool)
        return cls(order, cap, slack, marks, pool)

    def preview(self, rows, rng):
        """Freeze the compute placement before receiving the accepted length."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("supply a NumPy Generator")
        h = self.capacity-self.slack
        layer = np.arange(len(h))[:, None]
        spare = h[:, None] + np.arange(self.slack)
        # Uniformly shuffle each of the two priority classes. Demand is
        # moved ahead of both, so no precomputed acceptance is needed.
        order = self.order.copy()
        ids = rng.permuted(order[layer, spare], axis=1)
        rank = np.argsort(~self.marks[layer, ids], axis=1, kind="stable")
        order[layer, spare] = ids[layer, rank]
        plan = strict_cache.preview(order, rows, self.capacity, self.slack)
        core = strict_cache._top(self.order, h)
        incoming = plan.demand & ~core
        r = incoming.sum(1)
        unmarked = self.slack-self.marks.sum(1)
        population = self.pool.sum(1)
        denominator = np.maximum(population, 1)
        # Every unmarked item in the pool has inclusion probability
        # unmarked/population. Marked items always hit.
        numerator = ((incoming & ~self.marks).sum(1)*denominator
                     - (incoming & self.pool).sum(1)*unmarked)
        if np.any(unmarked > population) or np.any(numerator < 0):
            raise AssertionError("invalid unmarked population")
        left = self.marks & ~incoming
        overflow = (r+left.sum(1) > self.slack)[:, None]
        surviving = left & ~overflow
        pool = np.where(overflow, left, self.pool & ~incoming)
        pool[r >= self.slack] = False
        released_from = core | plan.demand
        strict_cache._readonly(surviving, pool, released_from, numerator, denominator)
        return MarkedPlan(plan, self.capacity, self.slack, surviving, pool, released_from,
                          numerator, denominator)


@dataclass(frozen=True, eq=False)
class MarkedPlan:
    placement: strict_cache.Plan
    _capacity: np.ndarray
    _slack: int
    _surviving: np.ndarray
    _pool: np.ndarray
    _sources: np.ndarray
    expected_numerator: np.ndarray
    expected_denominator: np.ndarray

    def finish(self, kept):
        """Return the sampled state, its marginal law, and mandatory repairs."""
        done = self.placement.finish(kept)
        spare = strict_cache._top(done.order, self._capacity) & ~done.target
        marks = self._surviving | (self._sources & spare)
        if (np.any(marks & ~spare) or np.any(spare & ~(marks | self._pool))
                or np.any(self._pool & (marks | done.target)) or np.any(self._pool.sum(1) > self._slack)):
            raise AssertionError("sample violates the spare-set law")
        strict_cache._readonly(marks)
        return MarkedState(done.order, self._capacity, self._slack, marks, self._pool), done.repairs

