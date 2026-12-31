"""Allocate per-layer displacement limits from separate reference streams.

Training uses the complete returns in each stream. The only training output
needed for replay is an integer quota per layer. A shared interval guard
still determines which displacements can be made at the current visit.
"""

from __future__ import annotations

import numpy as np

from .eviction_intervals import maximum_saves, return_intervals


def curve(visits, layers: int, limit: int) -> np.ndarray:
    """Compute per-layer maximum interval-packing curves for one request."""
    if type(layers) is not int or layers <= 0:
        raise ValueError("expected positive integer layers")
    if type(limit) is not int or limit < 0:
        raise ValueError("expected nonnegative integer limit")
    grouped = [[] for _ in range(layers)]
    for layer, demand, evicted in visits:
        if type(layer) is not int or not 0 <= layer < layers:
            raise ValueError("visit layer out of range")
        grouped[layer].append((layer, demand, evicted))
    out = np.zeros((layers, limit + 1), dtype=np.int64)
    for layer, stream in enumerate(grouped):
        # Removing other layers preserves all endpoint comparisons.
        intervals = return_intervals(stream)
        for depth in range(1, limit + 1):
            out[layer, depth] = maximum_saves(intervals, depth)
            if out[layer, depth] == len(intervals):
                out[layer, depth:] = len(intervals)
                break
    return out


def allocate(gain: np.ndarray, budget: int) -> tuple[int, ...]:
    """Maximize total packing count, preferring earlier layers on ties.

    Interval packing has nonincreasing marginal values by min-cost flow.
    At equal value we choose the smaller depth first within each layer.
    """
    arr = np.asarray(gain)
    if arr.ndim != 2 or arr.dtype.kind not in "iu" or not arr.size or arr[:, 0].any():
        raise ValueError("expected nonempty 2D integer curves starting at zero")
    layers, sizes = arr.shape
    if type(budget) is not int or not 0 <= budget <= layers * (sizes - 1):
        raise ValueError("invalid displacement budget")
    candidates = []
    for layer, row in enumerate(arr):
        # Subtract after conversion to prevent overflow on unsigned inputs.
        gains = [int(b)-int(a) for a, b in zip(row, row[1:])]
        if any(x < 0 for x in gains) or any(x < y for x, y in zip(gains, gains[1:])):
            raise ValueError("expected nondecreasing concave rows")
        candidates.extend((-x, layer, i) for i, x in enumerate(gains))
    quotas = [0]*layers
    for _, layer, _ in sorted(candidates)[:budget]:
        quotas[layer] += 1
    return tuple(quotas)


def restrict(actual, reference, demand, victims, quota, values, last):
    """Limit new holes before calling IntervalGuard.visit on valid inputs.

    Existing holes close at a demand or reference eviction. Of the
    candidates that would open a hole, only the cheapest remaining number
    can be chosen. Match the guard's price, last-demand and ID ordering.
    Because the guard requires a strict saving and a nonnegative premium,
    assigning the maximum price to other candidates makes them ineligible.
    This leaves outside victims and the shared suffix computation untouched.
    """
    if type(quota) is not int or quota < 0:
        raise ValueError("invalid local quota")
    left = reference - demand - victims
    remaining = quota - len(left-actual)
    if remaining < 0:
        raise ValueError("existing holes exceed quota")
    if remaining >= len(demand-actual):
        return values
    inside = left & actual
    if remaining >= len(inside):
        return values
    keep = sorted(inside, key=lambda e: (values[e], last[e], e))[:remaining] if remaining else ()
    forbidden = inside.difference(keep)
    high = max(values)
    result = list(values)
    for e in forbidden:
        result[e] = high
    return result
