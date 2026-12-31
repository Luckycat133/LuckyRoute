"""Bounded reuse of previously selected cold IDs on a fixed logical roster.

A rank is 1 for the most recent, 0 for absent. Read all k natives before
updating. Only the agreed retained length becomes visible to the next call.
"""
from __future__ import annotations

import numpy as np

from .rejection_audit import _ids


def recover(native, first, hot, capacity, kept, ranks=None):
    """Return all decisions [rows, layers, k] and the retained rank table."""
    _ids(native)
    _ids(first)
    n, layers, k = native.shape
    limits = np.asarray(capacity)
    if (first.shape != native.shape or first.dtype != native.dtype
            or not isinstance(hot, np.ndarray) or hot.ndim != 2 or hot.dtype != np.bool_
            or len(hot) != layers or max(first.max(), native.max()) >= hot.shape[1]
            or limits.shape not in [(), (layers,)] or limits.dtype.kind not in "iu"
            or np.any(limits < 0) or np.any(limits > hot.shape[1])
            or type(kept) is not int or not 0 <= kept <= n):
        raise ValueError("incompatible lists, roster, pin limits or retained count")
    limits = np.broadcast_to(limits, (layers,)).astype(np.int64)[:, None]
    if ranks is None:
        ranks = np.zeros_like(hot, dtype=np.int64)
    elif (not isinstance(ranks, np.ndarray) or ranks.shape != hot.shape or ranks.dtype.kind not in "iu"
          or np.any(ranks < 0) or np.any(ranks > limits) or np.any(ranks[hot])
          or np.any(np.sort(ranks) != np.maximum(
              0, (ranks > 0).sum(1)[:, None]-np.arange(hot.shape[1]-1, -1, -1)))):
        raise ValueError("invalid rank table")
    else:
        ranks = ranks.astype(np.int64)
    layer = np.arange(layers)[:, None]
    equal = native[..., None] == first[..., None, :]
    bought = equal.any(-1)
    subs = ~equal.any(-2)
    if np.any(~bought & hot[layer, native]) or np.any(subs & ~hot[layer, first]):
        raise ValueError("requires all resident natives and only resident substitutes")
    result = np.empty_like(native)
    committed = ranks
    for t, (x, p) in enumerate(zip(native, first)):
        old = ranks[layer, x]
        allowed = bought[t] | (old > 0)
        valid = np.concatenate([allowed, subs[t]], 1)
        take = valid & (np.cumsum(valid, axis=1) <= k)
        result[t] = np.concatenate([x, p], 1)[take].reshape(layers, k)
        touched = allowed & ~hot[layer, x]
        # An untouched pin shifts by one for each touched ID that was
        # previously behind it or absent. Scatter touched IDs in native order.
        delta = np.zeros_like(ranks)
        for j in range(k):
            prior = old[:, j:j+1]
            delta += touched[:, j:j+1] & ((prior == 0) | (prior > ranks))
        ranks = np.where(ranks > 0, ranks+delta, 0)
        ranks[layer, x] = np.cumsum(touched, axis=1)*touched
        ranks[ranks > limits] = 0
        if t+1 == kept:
            committed = ranks
    committed.setflags(write=False)
    return result, committed

