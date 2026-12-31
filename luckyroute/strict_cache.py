"""Bound admissions when the accepted LRU roster must be restored exactly.

Each layer uses one recency order. Its first C-s entries are the committed
roster. The next s are spare *occupied* slots. A tentative update moves all
rows to the front for computation. After acceptance, move only the committed
roster to the front of that tentative order. This preserves spare-slot order
and minimizes required repairs simultaneously for all positive prefix lengths.

Fixed-demand CPU model. No reservations on a running device.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cache_restore import _advance, _stack


def _top(order, count):
    mask = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(mask, order, np.arange(order.shape[1]) < count[:, None], axis=1)
    return mask


def _readonly(*values):
    for a in values:
        a.setflags(write=False)


@dataclass(frozen=True, eq=False)
class Commit:
    order: np.ndarray
    target: np.ndarray
    repairs: np.ndarray


@dataclass(frozen=True, eq=False)
class Plan:
    demand: np.ndarray
    during: np.ndarray
    loads: np.ndarray
    _prefixes: np.ndarray
    _logical: np.ndarray
    _capacity: np.ndarray

    def finish(self, kept):
        """A pure transition. Different outcomes may be audited on the same plan."""
        if type(kept) is not int or not 1 <= kept <= len(self._prefixes):
            raise ValueError("expected a positive accepted prefix length")
        partial = self._prefixes[kept-1]
        target = _top(partial, self._logical)
        full = self._prefixes[-1]
        other = ~np.take_along_axis(target, full, axis=1)
        result = partial.copy()
        suffix = np.arange(partial.shape[1]) >= self._logical[:, None]
        result[suffix] = full[other]
        repairs = (target & ~self.during).sum(1)
        floor = np.maximum(0, (self.demand | target).sum(1)-self._capacity)
        if not np.array_equal(repairs, floor):
            raise AssertionError("post-verification repairs exceed the per-call minimum")
        _readonly(result, target, repairs)
        return Commit(result, target, repairs)


def preview(order, rows, capacity, slack):
    """Plan one verification before knowing the accepted length.

    order[layer, :] lists every expert once. rows[position, layer, :]
    is the selected list in most-recent-first order. capacity is a vector
    of per-layer slot counts. slack may be an integer or a layer vector.
    Keep both counts constant when passing Commit.order to later calls.
    """
    _stack(order)
    layers, experts = order.shape
    if (not isinstance(rows, np.ndarray) or rows.ndim != 3 or not rows.size or rows.shape[1] != layers
            or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= experts)
            or np.any(np.diff(np.sort(rows, axis=-1), axis=-1) == 0)):
        raise ValueError("expected distinct in-range expert IDs per row and layer")
    cap = np.asarray(capacity)
    space = np.asarray(slack)
    if (cap.shape != (layers,) or cap.dtype.kind not in "iu"
            or space.shape not in ((), (layers,)) or space.dtype.kind not in "iu"
            or np.any(cap > experts) or np.any(cap < rows.shape[2]) or np.any(space < 0)
            or np.any(space > cap-rows.shape[2])):
        raise ValueError("invalid capacity or slack, each logical layer must hold one row")
    cap = cap.astype(np.int64)
    logical = cap-space.astype(np.int64)
    demand = np.zeros(order.shape, dtype=bool)
    demand[np.arange(layers)[:, None], rows] = True
    if np.any(demand.sum(1) > cap):
        raise ValueError("all requested experts must fit simultaneously")

    prefixes = np.empty(rows.shape[:2]+(experts,), dtype=order.dtype)
    tentative = order
    for j, selected in enumerate(rows):
        tentative = _advance(tentative, selected)
        prefixes[j] = tentative
    initial = _top(order, cap)
    during = _top(tentative, cap)
    loads = (demand & ~initial).sum(1)
    if np.any(demand & ~during) or np.any(during & ~(initial | demand)):
        raise AssertionError("invalid tentative placement")
    _readonly(demand, during, loads, prefixes, logical, cap)
    return Plan(demand, during, loads, prefixes, logical, cap)

