"""Calibrate sequential mixture admission without assuming a monotone cost.

An earlier load can avoid several later purchases. Each block therefore
contributes *signed* changes. For a given paid history the first passing
rank has an interval of thresholds. Refine those intervals one row at a
time, then sort their endpoints across blocks. CPU only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import mass_guard


@dataclass(frozen=True)
class Steps:
    """A right-continuous integer step function on representable ceilings [0,1)."""
    threshold: np.ndarray
    loads: np.ndarray

    def at(self, threshold):
        x = np.asarray(threshold, dtype=self.threshold.dtype)
        if not np.all((x >= 0) & (x < 1)):
            raise ValueError("ceiling must be in [0,1) at the curve precision")
        return self.loads[np.searchsorted(self.threshold, x, side="right")-1]

    def closest(self, target):
        """Minimize absolute count error, then take the smallest ceiling."""
        if type(target) is not int or target < 0:
            raise ValueError("expected a nonnegative integer target")
        i = int(np.argmin(abs(self.loads-target)))
        return float(self.threshold[i]), int(self.loads[i])


def _sum_events(positions, differences):
    order = np.argsort(positions, kind="stable")
    sorted_pos = positions[order]
    start = np.flatnonzero(np.r_[True, sorted_pos[1:] != sorted_pos[:-1]])
    changes = np.add.reduceat(differences[order], start)
    keep = changes != 0
    keep[0] = True
    return Steps(sorted_pos[start[keep]], np.cumsum(changes[keep]))


def combine(curves):
    """Add the loads of independent layers or shards. Equal endpoints coalesce."""
    items = tuple(curves)
    if not items or any(c.threshold.dtype != items[0].threshold.dtype for c in items):
        raise ValueError("need at least one curve and a common threshold precision")
    return _sum_events(np.concatenate([c.threshold for c in items]),
                       np.concatenate([np.diff(c.loads, prepend=np.int64(0)) for c in items]))


@dataclass(frozen=True)
class Partition:
    """Per-block histories sorted by block and then by their inclusive left endpoint."""
    block: np.ndarray
    left: np.ndarray
    loads: np.ndarray
    potential_breaks: int

    def changes(self):
        previous = np.r_[np.int64(0), self.loads[:-1]]
        return self.loads - np.where(self.left == 0, 0, previous)

    def total(self):
        return _sum_events(self.left, self.changes())


def _prefix(x):
    return np.concatenate([np.zeros_like(x[:, :1]), np.cumsum(x, axis=1)], axis=1)


def _tail(x):
    return _prefix(x[:, ::-1])[:, ::-1]


def partition(keys, scores, resident, k, width):
    """Return all nonempty threshold intervals of the paid-prefix CPU rule.

    The native and resident lists are computed once. A Boolean paid set is
    maintained per active interval, never per threshold in a global grid.
    Process large traces in whole-block shards and combine their totals.
    """
    if (not isinstance(keys, np.ndarray) or not isinstance(scores, np.ndarray)
            or not isinstance(resident, np.ndarray) or keys.ndim != 2
            or scores.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or keys.dtype.kind != "f" or type(width) is not int or width < 1 or len(keys) % width):
        raise ValueError("expected floating point gates, float32/64 scores and complete blocks")
    with np.errstate(invalid="raise", over="raise"):
        front = mass_guard.frontier(keys, scores, resident, k)
        cold = np.take_along_axis(scores, front.cold, axis=1)
        prefix = _prefix(cold)
        hot = _prefix(np.take_along_axis(scores, front.hot, axis=1))[:, ::-1]
        common = np.take_along_axis(hot, front.count, axis=1)
        total = common + np.take_along_axis(prefix, front.count, axis=1)
        return _split(front, cold, prefix, hot, common, total, resident, width)


def _split(front, cold, prefix, hot, common, total, resident, width):
    n, k = cold.shape
    block = np.arange(n//width)
    paid = np.zeros((len(block), len(resident)), dtype=bool)
    left = np.zeros(len(block), dtype=cold.dtype)
    right = np.ones_like(left)
    ranks = np.arange(k)[None, :]
    hot_count = int(resident.sum())

    for t in range(width):
        row = width*block+t
        ids, count = front.cold[row], front.count[row]
        free = np.take_along_axis(paid, ids, axis=1) & (ranks < count)
        size = np.arange(k+1)[None, :] + _tail(free.astype(np.int32))
        kept = prefix[row] + _tail(cold[row]*free)
        denom = np.maximum(total[row], kept + np.take_along_axis(hot[row], size, axis=1))
        distance = 1. - (common[row]+kept)/np.where(denom > 0., denom, 1.)
        valid = (size <= count) & (k-size <= hot_count) & (total[row] > 0)
        # Match the parallel fallback, including rounding on a boundary.
        cost = np.minimum(front.tv[row], np.where(valid, distance, np.inf))
        # For rank j: [cost[j], min(cost[:j])). No sorted-TV assumption.
        lo = np.maximum(left[:, None], cost)
        hi = np.empty_like(lo)
        hi[:, 0] = right
        hi[:, 1:] = np.minimum(right[:, None], np.minimum.accumulate(cost[:, :-1], axis=1))
        state, rank = np.nonzero(lo < hi)
        left, right = lo[state, rank], hi[state, rank]
        block, paid = block[state], paid[state]
        i, j = np.nonzero(ranks < rank[:, None])
        paid[i, ids[state[i], j]] = True

    order = np.lexsort((left, block))
    block, left, right = block[order], left[order], right[order]
    first = np.r_[True, block[1:] != block[:-1]]
    last = np.r_[first[1:], True]
    if (not np.array_equal(block[first], np.arange(n//width)) or (left[first] != 0).any()
            or (right[last] != 1).any() or not np.array_equal(right[~last], left[~first])):
        raise AssertionError("incomplete or overlapping ceiling intervals")
    # Exact-real upper bound. Floating arithmetic can evaluate the same
    # subset with different summation orders, so do not use it for sizing.
    breaks = sum(((1 << j)-1)*int(f) for j, f in enumerate(np.bincount(front.count.ravel())))
    return Partition(block, left, paid.sum(axis=1, dtype=np.int64)[order], breaks)

