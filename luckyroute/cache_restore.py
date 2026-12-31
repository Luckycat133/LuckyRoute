"""Minimize post-verification refills for every possible accepted prefix.

Each layer has equal-size slots. A call's demanded experts (including all
discarded work) must coexist. After verification the next logical roster
must be in memory up to a specified tolerance. No external staging or
free reloads. This is
a CPU reference with fixed demands, not a change to the serving runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _mask(x, ndim):
    return isinstance(x, np.ndarray) and x.dtype == np.bool_ and x.ndim == ndim and all(x.shape)


def _fill(current, required, priority):
    """Admit required items, then fill remaining slots from the old cache."""
    # Nonnegative scores win, in descending order. Ties go to smaller IDs.
    slots = (current.sum(1)-required.sum(1))[:, None]
    order = np.argsort(np.where(current & ~required, -priority, 1), axis=1, kind="stable")
    after = required.copy()
    after[np.arange(len(after))[:, None], order] |= np.arange(after.shape[1]) < slots
    return after


@dataclass(frozen=True, eq=False)
class Reservation:
    """One placement for all outcomes. Loads excludes final restoration."""
    during: np.ndarray
    loads: np.ndarray
    _targets: np.ndarray
    _tolerance: int

    def finish(self, kept):
        """Return the next physical cache and additional reads by layer."""
        if type(kept) is not int or not 1 <= kept <= len(self._targets):
            raise ValueError("expected a positive retained prefix length")
        target = self._targets[kept-1]
        missing = target & ~self.during
        refills = np.maximum(missing.sum(1)-self._tolerance, 0)
        # Keep spare slots unchanged on layers that need no repairs.
        if not refills.any():
            return self.during.copy(), refills
        # Preserve every resident target. Resolve choices among missing
        # targets by ID, without fetching items outside the target.
        add = missing & (np.cumsum(missing, axis=1) <= refills[:, None])
        return _fill(self.during, (target & self.during) | add, 0), refills


def reserve(physical, demand, targets, *, tolerance=0):
    """Return a simultaneous minimum-refill placement, before acceptance.

    Inputs are boolean arrays [layer, expert]. Targets has an additional
    leading axis for each possible positive accepted length. Outside demand,
    required sets must shrink by inclusion. At entry and exit at most
    tolerance entries per layer of the logical roster may be absent.
    This contract is closed under policies that admit only requested IDs.

    Sort the available non-demand residents by the last prefix requiring
    them. The resident part of each non-demand set is an initial segment.
    Holding demand and as much of that order as fits leaves the fewest
    possible missing entries for *each* outcome, even against a policy
    told the accepted length. This is a per-call conditional optimum.
    """
    if (not _mask(physical, 2) or not _mask(demand, 2) or not _mask(targets, 3)
            or demand.shape != physical.shape or targets.shape[1:] != physical.shape):
        raise ValueError("expected aligned boolean masks and nonempty prefix targets")
    cap = physical.sum(1)
    sizes = targets.sum(2)
    if (np.any(cap == 0) or np.any(demand.sum(1) > cap) or np.any(sizes > cap)
            or np.any(sizes != sizes[0])):
        raise ValueError("invalid demand, capacity or logical roster size")
    if type(tolerance) is not int or tolerance < 0 or np.any(sizes[0] < tolerance):
        raise ValueError("invalid number of permitted missing targets")
    outside = targets & ~demand
    if (np.any((outside[0] & ~physical).sum(1) > tolerance)
            or np.any(outside[1:] & ~outside[:-1])):
        raise ValueError("non-demand targets must be nested and within entry tolerance")
    during = _fill(physical, demand, outside.sum(0))
    loads = (demand & ~physical).sum(1)
    target_copy = targets.copy()
    for value in (during, loads, target_copy):
        value.setflags(write=False)
    return Reservation(during, loads, target_copy, tolerance)


def _stack(order):
    if (not isinstance(order, np.ndarray) or order.ndim != 2 or not all(order.shape)
            or order.dtype.kind not in "iu"
            or np.any(np.sort(order, axis=1) != np.arange(order.shape[1]))):
        raise ValueError("expected one permutation per layer")


def move_to_front(order, selected):
    """LRU stack after one row. The ordered row is most recent first."""
    _stack(order)
    if (not isinstance(selected, np.ndarray) or selected.ndim != 2 or len(order) != len(selected)
            or not selected.shape[1] or selected.dtype.kind not in "iu"
            or np.any(selected < 0) or np.any(selected >= order.shape[1])
            or np.any(np.diff(np.sort(selected, axis=1), axis=1) == 0)):
        raise ValueError("expected a nonempty list of distinct IDs per layer")
    return _advance(order, selected)


def _advance(order, selected):
    layers, n = order.shape
    row = np.arange(layers)[:, None]
    outside = np.ones(order.shape, dtype=bool)
    outside[row, selected] = False
    result = np.empty_like(order)
    k = selected.shape[1]
    result[:, :k] = selected
    result[:, k:] = order[outside[row, order]].reshape(layers, n-k)
    return result


def repair_curve(order, demand, capacity, maximum):
    """Post-call optimal refills at every slack 0..maximum, per layer.

    Supply the complete stack *after* the retained inputs. For slack s the
    top C-s form the target. One prefix count gives |D outside target|-s
    for every value. The identity prices fixed demands at nested sizes.
    It does not predict the trajectory after changing the routing rule.
    """
    _stack(order)
    cap = np.asarray(capacity)
    if (not _mask(demand, 2) or demand.shape != order.shape
            or cap.shape != (len(order),) or cap.dtype.kind not in "iu"
            or np.any(cap > order.shape[1]) or np.any(cap < demand.sum(1))
            or type(maximum) is not int or maximum < 0 or np.any(cap <= maximum)):
        raise ValueError("invalid demand, slack range or physical capacity")
    slots = cap.astype(np.int64)[:, None]-np.arange(maximum+1)
    row = np.arange(len(order))[:, None]
    seen = np.cumsum(demand[row, order], axis=1)
    return np.maximum(demand.sum(1)[:, None]-seen[row, slots-1]-np.arange(maximum+1), 0)
