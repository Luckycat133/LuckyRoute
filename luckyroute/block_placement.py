"""Static placement for fixed top-k routes and equal-cost expert transfers.

All functions are CPU-only. A verification block starts with the same resident
set and pays once for each distinct nonresident (layer, expert) pair. There is
no replacement or carry-over of temporary loads between blocks.
"""
from __future__ import annotations

import numpy as np

from ._safety import is_strict_int, require_positive_int


def block_counts(routes: np.ndarray, n_experts: int, width: int) -> np.ndarray:
    """Count blocks touching each expert for one [tokens, top-k] route trace.

    Blocks are contiguous, nonoverlapping, aligned at token zero. An incomplete
    final block is charged once. Pass independent sequences separately and sum
    their counts to prevent sharing across sequence boundaries.
    """
    e = require_positive_int(n_experts, "n_experts")
    width = require_positive_int(width, "width")
    ids = np.asarray(routes)
    if (ids.ndim != 2 or not ids.shape[0] or not 1 <= ids.shape[1] <= e
            or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= e).any()):
        raise ValueError("expected nonempty integer [tokens, top-k] routes with valid expert IDs")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("top-k IDs must be distinct within each token")
    if width == 1:
        return np.bincount(ids.ravel().astype(np.intp, copy=False), minlength=e)

    # Sorting the small w*k vectors avoids a dense [tokens, experts] bitmap.
    n, k = ids.shape
    end = (n // width) * width
    counts = np.zeros(e, dtype=np.int64)
    if end:
        groups = np.sort(ids[:end].reshape(-1, width * k), axis=1)
        first = np.ones(groups.shape, dtype=bool)
        first[:, 1:] = groups[:, 1:] != groups[:, :-1]
        counts += np.bincount(groups[first].astype(np.intp, copy=False), minlength=e)
    if end != n:
        counts[np.unique(ids[end:])] += 1
    return counts


def _bounds(value, layers: int, experts: int, name: str) -> np.ndarray:
    if is_strict_int(value):
        value = np.full(layers, value)
    a = np.asarray(value)
    if a.shape != (layers,) or a.dtype.kind not in "iu" or (a < 0).any() or (a > experts).any():
        raise ValueError(f"{name} must contain one integer in [0, {experts}] per layer")
    return a.astype(np.int64)


def optimal_placement(
    counts: np.ndarray,
    budget: int,
    *,
    minimum: int | np.ndarray = 0,
    maximum: int | np.ndarray | None = None,
    quantum: int = 1,
) -> np.ndarray:
    """Return a boolean [layers, experts] mask minimizing empirical cold loads.

    Let f[l,e] count the fixed blocks that need expert e in layer l. Making that
    expert resident saves exactly f[l,e] transfers, independently of every other
    decision. For any fixed layer capacity, swapping a chosen lower count for a
    higher one cannot worsen the objective. Thus an optimal layer set is a prefix
    of experts sorted by descending count.

    Capacities are multiples of the same quantum in every layer. Sums of consecutive
    quantum-sized groups in each prefix are nonincreasing. After taking mandatory
    groups, select the largest remaining marginal sums across all layers up to
    their upper bounds. Ordering tied groups by layer and then rank ensures the
    result is prefix-feasible. No other feasible selection of as many groups can
    have a larger sum. Expert ties within a layer go to the lower ID.

    This guarantee applies to the supplied counts. Cache dynamics, unequal sizes
    and routes that depend on placement invalidate the additive cost model.
    """
    freq = np.asarray(counts)
    if freq.ndim != 2 or not all(freq.shape) or freq.dtype.kind not in "iu" or (freq < 0).any():
        raise ValueError("counts must be a nonempty nonnegative integer [layers, experts] array")
    if not is_strict_int(budget) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    q = require_positive_int(quantum, "quantum")
    layers, experts = freq.shape
    if q > experts or budget % q:
        raise ValueError("quantum must fit a layer and divide the budget")
    if int(freq.max()) > np.iinfo(np.int64).max // q:
        raise OverflowError("a group of counts could exceed int64")
    lo = (_bounds(minimum, layers, experts, "minimum") + q - 1) // q
    hi = _bounds(experts if maximum is None else maximum, layers, experts, "maximum") // q
    groups = int(budget) // q
    if (lo > hi).any() or not int(lo.sum()) <= groups <= int(hi.sum()):
        raise ValueError("budget or capacity bounds are infeasible at this quantum")

    freq = freq.astype(np.int64, copy=False)
    order = np.argsort(-freq, axis=1, kind="stable")
    ranked = np.take_along_axis(freq, order[:, : (experts // q) * q], axis=1)
    gains = ranked.reshape(layers, -1, q).sum(axis=-1)
    rank = np.arange(gains.shape[1])
    eligible = (lo[:, None] <= rank) & (rank < hi[:, None])
    layer, group = np.nonzero(eligible)
    extra = groups - int(lo.sum())
    best = np.argsort(-gains[layer, group], kind="stable")[:extra]
    capacities = q * (lo + np.bincount(layer[best], minlength=layers))
    resident = np.empty(freq.shape, dtype=bool)
    np.put_along_axis(resident, order, np.arange(experts) < capacities[:, None], axis=1)
    return resident
