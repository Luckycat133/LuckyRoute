"""Predict whether an expert will be needed in the next few verifier calls.

Fit on separate, complete sequences of simultaneous layer demands. At run
time only the earlier calls of this request enter the predictor. Labels
include rejected work because those weights must be served too.
"""
from __future__ import annotations

import numpy as np

HORIZON = 8
SCALE = 1024
SMOOTH = 32
_BINS = 8
_COARSE = 2 * 7 * 5


def static_features(blocks, hot):
    """Static mask bit and within-layer frequency rank octile."""
    if (not isinstance(blocks, np.ndarray) or blocks.ndim != 2 or not all(blocks.shape)
            or blocks.dtype.kind not in "iu" or blocks.min() < 0 or not isinstance(hot, np.ndarray)
            or hot.shape != blocks.shape or hot.dtype != np.bool_):
        raise ValueError("expected nonnegative integer counts and a matching boolean roster")
    # Sort in descending count order even for unsigned counters. Ties favor smaller IDs.
    order = np.argsort(blocks.max()-blocks, axis=1, kind="stable")
    octile = np.argsort(order, axis=1)*_BINS // blocks.shape[1]
    return hot.astype(np.int64) * 35 * _BINS + octile


def labels(demands):
    """Training only. At the end of a request all future indicators are zero."""
    if (not isinstance(demands, np.ndarray) or demands.ndim != 3
            or not all(demands.shape) or demands.dtype != np.bool_):
        raise ValueError("expected boolean demand [calls, layers, experts]")
    future = np.zeros_like(demands)
    for d in range(1, min(len(demands), HORIZON+1)):
        future[:-d] |= demands[d:]
    return future


class History:
    """One request's state. Score before calling observe on the current demand."""

    def __init__(self, blocks, hot):
        self._base = static_features(blocks, hot)
        self.count = np.zeros(blocks.shape, dtype=np.int64)
        self.last = np.zeros_like(self.count)
        self._time = 0

    def buckets(self):
        # Age: unseen, 1, 2, 3-4, 5-8, 9-16, 17+. Count: 0, 1, 2-3, 4-7, 8+.
        age = np.searchsorted([1, 2, 4, 8, 16], self._time + 1 - self.last) + 1
        age[self.last == 0] = 0
        frequency = np.searchsorted([0, 1, 3, 7], self.count)
        return self._base + (5*age+frequency)*_BINS

    def observe(self, demand):
        if (not isinstance(demand, np.ndarray) or demand.dtype != np.bool_
                or demand.shape != self.count.shape):
            raise ValueError("one simultaneous boolean demand per layer required")
        self._time += 1
        self.count += demand
        self.last[demand] = self._time


def fit(blocks, hot, streams):
    """Fit a fixed-point table. Ignore demanded IDs, which cannot be evicted.

    Shrink each cell by 32 examples from the same age, frequency and mask
    bucket pooled across static ranks, with one positive and one negative
    pseudo-observation on the pooled rate. Round once, ties upward.
    """
    n = _COARSE * _BINS
    counts = np.zeros(n, dtype=np.int64)
    positives = np.zeros_like(counts)
    calls = groups = 0
    for stream in streams:
        history = History(blocks, hot)
        future = labels(stream)
        if stream.shape[1:] != blocks.shape:
            raise ValueError("different forecast and demand shapes")
        groups += 1
        for demand, target in zip(stream, future):
            cell = history.buckets()
            counts += np.bincount(cell[~demand], minlength=n)
            positives += np.bincount(cell[target & ~demand], minlength=n)
            calls += 1
            history.observe(demand)
    if not counts.any():
        raise ValueError("no candidate exposures for training")

    def pool(x):
        return np.repeat(x.reshape(_COARSE, _BINS).sum(axis=1), _BINS)

    # Use Python integers for products so a large training set cannot alter rounding.
    numer = positives.astype(object)*(pool(counts)+2) + SMOOTH*(pool(positives)+1)
    denom = (counts.astype(object)+SMOOTH)*(pool(counts)+2)
    table = ((2*SCALE*numer+denom)//(2*denom)).astype(np.int64)
    return table, dict(groups=groups, calls=calls, exposures=int(counts.sum()),
                       positives=int(positives.sum()), occupied=int(np.count_nonzero(counts)),
                       cells=n, horizon=HORIZON, scale=SCALE, smoothing=SMOOTH)

def independent(demand, initial, caps, risk):
    """Controls without access to the reference. Empty slots are always used first."""
    T, L, E = demand.shape
    caps = np.asarray(caps, dtype=np.int64)
    if (initial.shape != (L, E) or demand.dtype != np.bool_ or initial.dtype != np.bool_
            or not min(T, L, E) or caps.shape != (L,) or risk.shape != demand.shape
            or np.any(caps < 1) or np.any(caps > E) or np.any(initial.sum(1) > caps)
            or np.any(demand.sum(2) > caps)):
        raise ValueError("invalid demand, starting state or capacity")
    layer_ids = np.arange(L)[:, None]
    slot = np.arange(E)
    out = {k: np.empty((T, L), dtype=np.int64) for k in ("lru", "decay", "standalone")}
    for rule in ("lru", "decay", "standalone"):
        cache = initial.astype(bool, copy=True)
        last = np.full((L, E), -1, dtype=np.int64)
        freq = initial.astype(np.float64)
        for t in range(T):
            need = demand[t]
            missing = need & ~cache
            out[rule][t] = missing.sum(axis=1)
            protected = ~cache | need
            if rule == "decay":
                freq *= 0.96
                freq[missing] = 0.0
                freq[need] += 1.0
                order = np.lexsort((last, freq, protected), axis=-1)
            elif rule == "lru":
                order = np.argsort(np.where(protected, T + 1, last), axis=1, kind="stable")
            else:
                order = np.lexsort((last, risk[t], protected), axis=-1)
            need_evict = np.maximum(0, cache.sum(axis=1) + out[rule][t] - caps)
            cache[layer_ids, order] &= ~(slot < need_evict[:, None])
            cache |= need
            last[need] = t
    return out
