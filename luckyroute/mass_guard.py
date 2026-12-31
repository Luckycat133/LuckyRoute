"""Gate-mass constrained routing on a fixed resident set.

This reference is shared by the NumPy replay and the MLX teacher-forced
experiment. It is deliberately separate from the production serving path.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Frontier(NamedTuple):
    exact: object
    cold: object
    hot: object
    count: object
    tv: object


def _top(xp, keys, k):
    if xp is np:
        return np.argsort(-keys, axis=-1, kind="stable")[:, :k]
    return xp.argsort(-keys, axis=-1)[:, :k]


def frontier(keys, scores, resident, k, *, xp=np) -> Frontier:
    """Evaluate all k+1 gate-mass distances without materializing dense gates.

    Rows contain finite selection keys, nonnegative unnormalized mixing scores
    and one common resident mask. Expert bias enters keys but never scores.
    MLX callers provide device arrays satisfying these preconditions.
    """
    if (keys.ndim != 2 or scores.shape != keys.shape or resident.shape != (keys.shape[1],)
            or not keys.shape[0] or type(k) is not int or not 1 <= k <= keys.shape[1]):
        raise ValueError("expected [rows, experts] keys and scores, [experts] mask, and valid k")
    if xp is np and (resident.dtype != np.bool_ or not np.isfinite(keys).all()
                     or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("expected finite keys, nonnegative scores and a boolean resident mask")
    exact = _top(xp, keys, k)
    flags = resident[exact]
    count = xp.sum(~flags, axis=1, keepdims=True)
    # Partition only the selected k into cold-first order, preserving key order.
    permutation = _top(xp, -(xp.arange(k) + k * flags.astype(xp.int32)), k)
    cold = xp.take_along_axis(exact, permutation, axis=1)
    hot = _top(xp, xp.where(resident, keys, -float("inf")), k)

    def running(ids):
        mass = xp.take_along_axis(scores, ids, axis=1)
        return xp.concatenate([xp.zeros_like(mass[:, :1]), xp.cumsum(mass, axis=1)], axis=1)

    j = xp.arange(k + 1)[None, :]
    recovered = running(cold)
    kept_hot = running(hot)[:, ::-1]
    exact_hot = xp.take_along_axis(kept_hot, count, axis=1)
    total = exact_hot + xp.take_along_axis(recovered, count, axis=1)
    proposed = kept_hot + recovered
    common = exact_hot + recovered
    denom = xp.maximum(total, proposed)
    tv = xp.clip(1.0 - common / xp.where(denom > 0, denom, 1.0), 0., 1.)
    # With positive exact mass, a zero-mass proposal has no overlap. The
    # expression above assigns it 1, preserving monotonicity for all j <= c.
    valid = (j < count) & (k - j <= xp.sum(resident)) & (total > 0)
    # An exact zero-mass row is undefined as a distribution. Leave it untouched.
    tv = xp.where(j == count, 0., xp.where(valid, tv, float("inf")))
    return Frontier(exact, cold, hot, count, tv)


def membership(ids, experts, *, xp=np):
    """Return a per-row bitmask with no host synchronization."""
    if xp is np:
        mask = np.zeros((len(ids), experts), dtype=bool)
        np.put_along_axis(mask, ids, True, axis=-1)
        return mask
    return xp.any(ids[:, :, None] == xp.arange(experts), axis=1)


def visible_prefix(ids, experts, width, *, xp=np):
    if type(width) is not int or width < 1 or ids.shape[0] % width:
        raise ValueError("expected complete blocks of one ordered sequence")
    seen = membership(ids, experts, xp=xp).reshape(-1, width, experts)
    seen = (np.logical_or.accumulate(seen, axis=1) if xp is np
            else xp.cummax(seen.astype(xp.int32), axis=1) > 0)
    return seen.reshape(-1, experts)


def select(keys, curve: Frontier, threshold: float, width: int, *, xp=np):
    """Use fewest cold IDs on this frontier, then recover paid exact experts.

    Causal recovery retains every selected exact expert. The only evictions are
    non-exact hot substitutes. Thus TV cannot increase, and no additional cold
    ID is charged in any block. Only normalized gate distributions are bounded.
    """
    if not 0 <= threshold < 1:
        raise ValueError("threshold must be in [0, 1)")
    k, experts = curve.exact.shape[1], keys.shape[1]
    count = xp.argmax((curve.tv <= threshold).astype(xp.int32), axis=1, keepdims=True)
    # Use the first j cold entries and the first k-j hot entries, in reverse
    # order for hot entries. Final selection restores the original key order.
    start = xp.where(xp.arange(k)[None, :] < count, curve.cold, curve.hot[:, ::-1])
    chosen = membership(start, experts, xp=xp)
    visible = visible_prefix(start, experts, width, xp=xp)
    eligible = chosen | (visible & membership(curve.exact, experts, xp=xp))
    return _top(xp, xp.where(eligible, keys, -float("inf")), k)


def critical_thresholds(curve: Frontier, experts: int, width: int) -> np.ndarray:
    """Return one critical threshold per distinct exact cold block request.

    The union at any threshold t is count(critical > t). An unavailable hot
    replacement gives +infinity. A zero threshold is retained for completeness.
    """
    n, k = curve.exact.shape
    if type(width) is not int or width < 1 or n % width:
        raise ValueError("width must divide row count")
    table = np.full((n // width, experts), -1., dtype=np.float64)
    row, rank = np.nonzero(np.arange(k)[None, :] < curve.count)
    # This is TV[r-1] in exact arithmetic. Take the running minimum to
    # preserve the first-feasible rule even at a floating-point tie.
    limits = np.minimum.accumulate(curve.tv, axis=1)
    np.maximum.at(table, (row // width, curve.cold[row, rank]), limits[row, rank])
    return table[table >= 0]


def match_union(critical, target: int) -> float:
    """Find the attainable cold union closest to target. Break ties toward lower TV."""
    values = np.asarray(critical)
    if (values.ndim != 1 or np.isnan(values).any() or (values < 0).any()
            or ((values > 1) & np.isfinite(values)).any() or type(target) is not int or target < 0):
        raise ValueError("invalid critical thresholds or target")
    candidates, counts = np.unique(np.concatenate(([0.], values)), return_counts=True)
    attainable = values.size + 1 - counts.cumsum()
    finite = candidates < 1
    return float(candidates[finite][np.argmin(np.abs(attainable[finite] - target))])
