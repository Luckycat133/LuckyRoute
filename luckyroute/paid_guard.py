"""Charge only new cold experts when enforcing a local mixture bound."""
from __future__ import annotations

import numpy as np

from . import mass_guard as mg


def select_paid(keys, scores, resident, k, threshold, width, *, xp=np):
    """Use the shortest cold prefix after crediting earlier *actual* choices.

    For each rank r, evaluate the union of the first r original cold IDs and
    the original cold IDs already paid in this block. Complete it with the
    best residents. These sets are nested on cold IDs, so the first feasible
    rank minimizes new loads in this conditional family. Its new IDs are
    contained in the parallel first pass, even when membership is noncontiguous.
    Blocks are independent. The only sequential loop is over verification width.
    """
    if (type(width) is not int or width < 1 or keys.shape[0] % width
            or not 0 <= threshold < 1):
        raise ValueError("expected full blocks and a threshold in [0,1)")
    curve = mg.frontier(keys, scores, resident, k, xp=xp)
    mask = _paid_mask(curve, scores, resident, threshold, width, xp=xp)
    return mg._top(xp, xp.where(mask, keys, -float("inf")), k)


def _paid_mask(curve, scores, resident, threshold, width, *, xp=np):
    """Mask before the final top k. Every eligible cold ID survives."""
    n, experts = scores.shape
    k = curve.exact.shape[1]
    ranks = xp.arange(k)[None, :]
    orig = ranks < curve.count
    hot_total = xp.sum(resident)

    def prefix(values):
        return xp.concatenate([xp.zeros_like(values[:, :1]), xp.cumsum(values, axis=1)], axis=1)

    def tail(values):
        return prefix(values[:, ::-1])[:, ::-1]

    g = xp.take_along_axis(scores, curve.cold, -1)
    cold_mass = prefix(g)
    hot_mass = prefix(xp.take_along_axis(scores, curve.hot, -1))[:, ::-1]
    h = xp.take_along_axis(hot_mass, curve.count, -1)
    total = h + xp.take_along_axis(cold_mass, curve.count, -1)
    paid = xp.zeros((n // width, experts), dtype=xp.bool_)
    eligible = []
    for t in range(width):
        rows = slice(t, n, width)
        cold = curve.cold[rows]
        free = xp.take_along_axis(paid, cold, -1) & orig[rows]
        # For a prefix of r cold IDs, only paid IDs of rank >= r are extra.
        count = xp.arange(k + 1)[None, :] + tail(free.astype(xp.int32))
        kept = cold_mass[rows] + tail(g[rows] * free)
        added_hot = xp.take_along_axis(hot_mass[rows], count, -1)
        denom = xp.maximum(total[rows], kept + added_hot)
        distance = 1. - (h[rows] + kept) / xp.where(denom > 0., denom, 1.)
        valid = ((count <= curve.count[rows]) & (k-count <= hot_total)
                 & (total[rows] > 0) & (distance <= threshold))
        # The parallel representative is feasible after adding paid originals,
        # including its exact fallback. Retain it even at a rounded threshold.
        feasible = valid | (curve.tv[rows] <= threshold)
        r = xp.argmax(feasible.astype(xp.int32), axis=1, keepdims=True)
        # A sentinel column keeps empty prefixes empty on both NumPy and MLX.
        introduced = xp.where(ranks < r, cold, experts)
        paid = paid | mg.membership(introduced, experts + 1, xp=xp)[:, :-1]
        exact = mg.membership(curve.exact[rows], experts, xp=xp)
        eligible.append(resident | (paid & exact))
    return xp.stack(eligible, axis=1).reshape(n, experts)
