"""Fit one small table of suffix values for each additive omission objective.

A feature uses the current native shortlist and its history within this block.
Only fit() walks backwards. It evaluates later decisions as if the expert had
not yet been requested, so a purchase at the current row cannot leak into a
training label for that row.
"""
from __future__ import annotations

import math
import numpy as np

HISTORY = 3
CUTS = (.25, .5, 1.)
LEVELS = len(CUTS)+1


def features(ids, offers, experts, price):
    """Encode (position, count, native rank, normalized offer band)."""
    if (ids.ndim != 3 or not ids.size or offers.shape != ids.shape or ids.dtype.kind not in "iu"
            or offers.dtype.kind not in "fiu" or not np.isfinite(offers).all() or (offers < 0).any()
            or type(experts) is not int or not 1 <= experts <= 65536 or ids.max() >= experts
            or ids.min() < 0 or np.any(np.diff(np.sort(ids), axis=-1) == 0)
            or type(price) not in (int, float) or not math.isfinite(price) or price <= 0):
        raise ValueError("expected distinct native IDs, nonnegative offers and a positive fit fee")
    blocks, width, k = ids.shape
    seen = np.zeros((blocks, experts), dtype=np.int64)
    codes = np.empty_like(ids, dtype=np.int64)
    for t in range(width):
        ix = (np.arange(blocks)[:, None], ids[:, t])
        index = t*HISTORY+np.minimum(seen[ix], HISTORY-1)
        band = sum(offers[:, t] >= c*price for c in CUTS)
        codes[:, t] = (index*k+np.arange(k))*LEVELS+band
        seen[ix] += 1
    return codes


def fit(ids, offers, experts, price, *, shrink=16):
    """Fit expected future cost under later table decisions, in units of price.

    The cost observed on a realized suffix can exceed one on the no-buy
    branch. Keep that cost in the target. Cap the final credit at one.
    """
    if type(shrink) is not int or shrink <= 0:
        raise ValueError("a positive smoothing count is required")
    codes = features(ids, offers, experts, price)
    blocks, width, k = ids.shape
    size = HISTORY*k*LEVELS
    table = np.zeros((width, size))
    future = np.zeros((blocks, experts))
    for t in reversed(range(width)):
        ix = (np.arange(blocks)[:, None], ids[:, t])
        local = codes[:, t] - t*size
        has_loss = offers[:, t] > 0  # zero on resident IDs
        count = np.bincount(local[has_loss], minlength=size)
        total = np.bincount(local[has_loss], weights=future[ix][has_loss], minlength=size)
        estimate = np.full(size, total.sum()/max(count.sum(), 1))
        for group in (k*LEVELS, LEVELS, 1):
            effective = count.reshape(-1, group).sum(1)
            combined = total.reshape(-1, group).sum(1)
            estimate = np.repeat((combined+shrink*estimate[::group])/(effective+shrink), group)
        table[t] = np.clip(estimate, 0., 1.).astype(np.float32)
        ask = offers[:, t] >= price*(1.-table[t, local])
        # An absent or zero-cost ID cannot trigger a purchase here.
        cost = np.minimum(offers[:, t], price)/price
        future[ix] = np.where(has_loss & ask, 1., future[ix]+cost)
    return table.ravel().astype(np.float32)


def recommend(offers, credit, fee):
    if (type(fee) not in (float, int) or not math.isfinite(fee) or fee < 0
            or offers.shape != credit.shape or not np.isfinite(offers).all() or np.any(offers < 0)
            or not np.isfinite(credit).all() or np.any((credit < 0) | (credit > 1))):
        raise ValueError("expected a nonnegative fee and offers with matching unit-scale credits")
    return (offers > 0) & (offers >= fee*(1.-credit.astype(float)))
