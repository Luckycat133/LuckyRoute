"""Reconsider substitutes without adding another cold request at fixed gates.

All choices use identical native lists, uniform proposals and prefix masks.
The exchange policy compares at most k+1 pairs of key-ordered prefixes.
It maximizes the local key sum within that family subject to a gate TV
ceiling set by restricted recovery. Arbitrary subsets are outside the claim.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import mass_guard as mg


class Choices(NamedTuple):
    native: object
    proposal: object
    restricted: object
    full: object
    exchange: object


def route(keys, scores, hot, k, delta, width, *, xp=np):
    """Return all arms in original key order, one complete stream of blocks.

    MLX callers supply finite keys and positive mixing scores. NumPy is
    the CPU reference. The resident list is constant for all rows.
    """
    if (keys.ndim != 2 or scores.shape != keys.shape or not keys.shape[0]
            or hot.shape != (keys.shape[1],) or type(k) is not int or not 1 <= k <= keys.shape[1]
            or type(width) is not int or width < 1 or keys.shape[0] % width
            or isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (int, float, np.number))
            or not math.isfinite(delta) or delta < 0):
        raise ValueError("expected complete blocks, a matching mask and a finite nonnegative penalty")
    if xp is np and (keys.dtype.kind != "f" or scores.dtype.kind != "f" or hot.dtype != np.bool_
                     or not np.isfinite(keys).all() or not np.isfinite(scores).all() or scores.min() <= 0):
        raise ValueError("expected finite floating keys, positive scores and a boolean roster")
    n, experts = keys.shape

    def top(mask):
        return mg._top(xp, xp.where(mask, keys, -float("inf")), k)

    def get(values, ids):
        return xp.take_along_axis(values, ids, axis=1)

    native = mg._top(xp, keys, k)
    original = mg.membership(native, experts, xp=xp)
    adjusted = mg._top(xp, keys-delta*(~hot).astype(keys.dtype), k)
    selected = mg.membership(adjusted, experts, xp=xp)
    proposal = top(selected)
    paid = mg.visible_prefix(adjusted, experts, width, xp=xp)
    restricted = top(selected | (original & paid))
    full = top(paid | hot)

    # Every available native ranks ahead of every substitute. In restricted
    # recovery the remaining positions contain the best resident substitutes.
    # At j exchanges replace the j weakest of these with the j best eligible
    # cold substitutes. Do not assume increasing j increases either objective.
    extra = paid & ~hot & ~original
    cold = top(extra)
    common = get(original, restricted)
    size = xp.sum((~common).astype(xp.int32), axis=1)
    limit = xp.minimum(size, xp.sum(extra.astype(xp.int32), axis=1))
    # A rounded subtraction can tie two distinct cold keys. If the proposal
    # includes a nonnative cold ID, fall back to the restricted selection.
    regular = xp.all(original | hot | ~selected, axis=1)
    limit = xp.where(regular, limit, 0)
    j = xp.arange(k+1)
    add = xp.arange(k)[None, None, :] < j[None, :, None]
    pool = xp.where(add, cold[:, None, :], restricted[:, None, ::-1])
    flattened = pool.reshape(n, (k+1)*k)

    def sums(array):
        return xp.sum(get(array, flattened).reshape(n, k+1, k), axis=-1)

    value = sums(keys)
    mass = sums(scores)
    native_mass = xp.sum(get(scores, native), axis=-1)
    # TV = 1 - shared_mass / max(native_mass, selected_mass). The numerator
    # is fixed. Empty overlap implies TV = 1 for every candidate.
    feasible = (j[None, :] <= limit[:, None]) & (
        (mass <= xp.maximum(native_mass, mass[:, 0])[:, None]) | (size == k)[:, None])
    best = xp.argmax(xp.where(feasible, value, -float("inf")), axis=1)
    chosen = pool[xp.arange(n), best, :]
    exchange = top(mg.membership(chosen, experts, xp=xp))
    # Compare again in the final reduction order to avoid accepting changes
    # due to the order used when summing the reversed substitutes above.
    def total(arr, ids):
        return xp.sum(get(arr, ids), axis=1)

    safe = (total(keys, exchange) >= total(keys, restricted)) & (
        (total(scores, exchange) <= xp.maximum(native_mass, total(scores, restricted))) | (size == k))
    exchange = xp.where(safe[:, None], exchange, restricted)
    return Choices(native, proposal, restricted, full, exchange)
