"""Finite-batch reference policies for evaluating ordered verify blocks on CPU.

Inputs are selection keys (including router bias). The caller recomputes mixing
weights from the original gate outputs. A block must contain one ordered stream.
These functions do not simulate cache replacement or execute the MoE.
"""
from __future__ import annotations

import math

import numpy as np

from ._safety import _ordered_top


def _top_sums(keys: np.ndarray, k: int):
    order = _ordered_top(keys, k)
    scores = np.take_along_axis(keys, order, axis=-1)
    sums = np.cumsum(scores, dtype=np.float64, axis=-1)
    return order, np.pad(sums, ((0, 0), (1, 0)))


def _validate(keys, stage_one, resident):
    x = np.asarray(keys, dtype=np.float64)
    first, hot = np.asarray(stage_one), np.asarray(resident)
    if x.ndim != 3 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty [blocks, positions, experts] keys")
    n, width, e = x.shape
    if hot.shape != (e,) or hot.dtype != np.bool_:
        raise ValueError("resident must be a boolean vector over experts")
    if (first.ndim != 3 or first.shape[:2] != x.shape[:2] or not 0 < first.shape[2] <= e
            or not np.issubdtype(first.dtype, np.integer)
            or (first < 0).any() or (first >= e).any()
            or (np.diff(np.sort(first, axis=-1), axis=-1) == 0).any()):
        raise ValueError("invalid first-pass expert indices")
    return x, first.astype(np.intp, copy=False), hot


def _inputs(keys, stage_one, resident):
    x, first, hot = _validate(keys, stage_one, resident)
    requested = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(requested, first, True, axis=-1)
    return x, first, hot, requested


def required_cold(keys, stage_one, resident, *, prefix=False) -> np.ndarray:
    """Conservative per-block lower bound, with a witness for each required ID.

    Alternatives may use residents and any first-pass ID visible to the row.
    They must preserve *each* first-pass key sum. An ID is necessary if removing
    it makes even the best remaining k-set fail on some row. Compare the first
    k+1 scores once, ignoring ambiguous floating point gaps. The bound does not
    apply to alternative first passes, arbitrary outside IDs or prefix budgets.
    """
    x, first, hot, requested = _inputs(keys, stage_one, resident)
    k = first.shape[-1]
    universe = (np.logical_or.accumulate(requested, axis=1) if prefix
                else np.any(requested, axis=1, keepdims=True))
    allowed = np.where(hot | universe, x, -np.inf)
    best = _ordered_top(allowed, k + 1)
    values = np.take_along_axis(allowed, best, axis=-1)
    spare = values[..., k:k+1] if k < x.shape[-1] else -np.inf
    target = np.take_along_axis(x, first, axis=-1).sum(axis=-1, keepdims=True)
    without = values[..., :k].sum(axis=-1, keepdims=True) - values[..., :k] + spare
    tol = 4 * np.finfo(float).eps * (k + 2)**2 * np.max(np.abs(x), axis=-1, keepdims=True)
    witness = np.zeros_like(requested)
    np.put_along_axis(witness, best[..., :k], without < target - tol, axis=-1)
    return np.any(witness, axis=1) & ~hot


def rerank_blocks(keys, stage_one, resident, policy="prefix") -> np.ndarray:
    """Rerank [blocks, positions, experts] given distinct first-pass indices.

    'full' and 'prefix' maximize the raw key sum within a fixed eligibility
    mask. 'minimum' minimizes *new* unit-cost fetches subject to preserving the
    first-pass sum, then maximizes the sum at that count. 'budget' relaxes this
    to preserving every cumulative prefix sum within each block. These last
    two modes may only introduce a cold expert if the current first pass
    requested it. 'deferred' minimizes new fetches over all proposals so
    far, including earlier unpaid IDs. It charges them upon first use.
    Optimality is per position given the actual prefix.
    """
    if policy in ("prefix", "full"):
        x, first, hot, requested = _inputs(keys, stage_one, resident)
        eligible = (np.logical_or.accumulate(requested, axis=1) if policy == "prefix"
                    else np.any(requested, axis=1, keepdims=True))
        return _ordered_top(np.where(eligible | hot, x, -np.inf), first.shape[2])
    if policy not in ("minimum", "budget", "deferred"):
        raise ValueError("expected prefix, full, minimum, budget or deferred")
    x, first, hot = _validate(keys, stage_one, resident)
    n, width, e = x.shape
    k = first.shape[2]
    credit = np.zeros((n, 1))
    paid = np.broadcast_to(hot, (n, e)).copy()
    visible = np.zeros_like(paid) if policy == "deferred" else None
    result = np.empty(first.shape, dtype=np.intp)
    ranks = np.arange(k)[None, :]
    for t in range(width):
        row, selected = x[:, t], first[:, t]
        free, free_sums = _top_sums(np.where(paid, row, -np.inf), k)
        if visible is None:
            # Order this shortlist by ID first so ties match the full scan.
            candidates = np.sort(selected, axis=1)
            scores = np.take_along_axis(row, candidates, axis=1)
            charged = np.take_along_axis(paid, candidates, axis=1)
            order, new_sums = _top_sums(np.where(charged, -np.inf, scores), k)
            new = np.take_along_axis(candidates, order, axis=1)
        else:
            np.put_along_axis(visible, selected, True, axis=1)
            charged = np.take_along_axis(paid, selected, axis=1)
            new, new_sums = _top_sums(np.where(visible & ~paid, row, -np.inf), k)
        floor = np.take_along_axis(row, selected, axis=1).sum(axis=1, keepdims=True) - credit
        # Column j gives the optimal value for exactly j cold introductions.
        # Missing free/new entries have -inf value, so holes stay infeasible.
        totals = free_sums[:, ::-1] + new_sums
        feasible = totals >= floor
        # With every proposed new ID, the proposal itself is feasible.
        # Its paid members can only improve when replaced by the best
        # paid entries. This common tie needs no scalar summation.
        all_new = k - charged.sum(axis=1)
        feasible[np.arange(n), all_new] = True
        # Recheck ties with identical summation semantics. Near cancellation,
        # the relevant error scale is the largest input, not the net sum.
        tol = 4 * np.finfo(np.float64).eps * k**2 * np.max(np.abs(row), axis=1, keepdims=True)
        near = np.abs(totals[:, :k] - floor) <= tol
        for i, j in zip(*np.nonzero(near & (ranks < all_new[:, None]))):
            chosen = np.concatenate((free[i, :k-j], new[i, :j]))
            feasible[i, j] = math.fsum(row[i, chosen]) + credit[i, 0] >= math.fsum(row[i, selected[i]])
        count = np.argmax(feasible, axis=1)[:, None]
        picks = np.where(ranks < count, new, np.take_along_axis(free, ranks - count, axis=1))
        if policy == "budget":
            gain = np.take_along_axis(row, picks, axis=1).sum(axis=1, keepdims=True) - floor
            credit = np.maximum(gain, 0.0)
        np.put_along_axis(paid, picks, True, axis=1)
        # Keep a deterministic expert order for the downstream weighted sum.
        picks.sort(axis=1)
        order = _ordered_top(np.take_along_axis(row, picks, axis=1), k)
        result[:, t] = np.take_along_axis(picks, order, axis=1)
    return result
