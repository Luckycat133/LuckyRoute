"""Online admission with an explicit price per distinct cold expert.

The eligible set at a position is the union of its native top-k and all
residents. Only a previous position in the same block can reduce a price.
The offline comparisons here concern fixed inputs and a unit load model.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import mass_guard as mg


class Decision(NamedTuple):
    ids: object
    native: object
    charge: object  # Same column order as native, zero on residents.


def _check(z, hot, k, width, price, xp):
    if (z.ndim != 2 or not z.shape[0] or hot.shape != (z.shape[1],)
            or type(k) is not int or not 1 <= k <= z.shape[1]
            or type(width) is not int or width <= 0 or z.shape[0] % width
            or isinstance(price, (bool, np.bool_))
            or not isinstance(price, (float, int, np.floating, np.integer))
            or not math.isfinite(price) or price < 0):
        raise ValueError("expected complete blocks, k and a finite nonnegative price")
    if xp is np and (not np.isfinite(z).all() or z.dtype not in (np.float32, np.float64)
                     or hot.dtype != np.bool_ or hot.sum() < k):
        raise ValueError("expected finite floating keys and a boolean roster with at least k entries")


def _ordered(keys, ids, xp):
    # Return original-key order, so tie handling and the subsequent mixing
    # reduction use the same convention as the native control.
    chosen = mg.membership(ids, keys.shape[1], xp=xp)
    return mg._top(xp, xp.where(chosen, keys, -float("inf")), ids.shape[-1])


def mixture_keys(keys, scores, resident, k, *, xp=np):
    """Add one key unit per native mixture unit, only on native IDs.

    The native set is unchanged. Losing a native ID now costs its original
    key advantage plus its share of native gate mass. These transformed
    keys must never be used for the final mixing weights.
    """
    _check(keys, resident, k, 1, 0., xp)
    if scores.shape != keys.shape:
        raise ValueError("expected aligned keys and scores")
    native = mg._top(xp, keys, k)
    mass = xp.sum(xp.take_along_axis(scores, native, -1), axis=1, keepdims=True)
    if xp is np and (not np.isfinite(scores).all() or (scores < 0).any()
                     or not np.isfinite(mass).all() or (mass <= 0).any()):
        raise ValueError("expected nonnegative scores with positive native mass")
    return keys + xp.where(mg.membership(native, keys.shape[1], xp=xp), scores, 0.) / mass


def residual_price(keys, resident, k, price, width, *, carry=True, xp=np):
    """Optimize the current key sum against remaining prices.

    A selected cold ID spends its entire residual. For an omitted native ID,
    bank the smallest nonnegative penalty that still keeps its adjusted
    key at or below the selected cutoff. In a tie it may spend its residual
    without actually being loaded. The ablation with carry=False credits
    previous purchases only. Device calls assume finite keys and >= k residents.
    """
    _check(keys, resident, k, width, price, xp)
    if type(carry) is not bool:
        raise ValueError("carry must be a boolean")
    n, e = keys.shape
    native = mg._top(xp, keys, k)
    active = mg.membership(native, e, xp=xp)
    initial = (~resident).astype(keys.dtype) * float(price)
    remaining = xp.broadcast_to(initial[None, :], (n // width, e))
    chosen, charges = [], []
    for t in range(width):
        rows = slice(t, n, width)
        z = keys[rows]
        adj = xp.where(active[rows] | resident, z - remaining, -float("inf"))
        pick = mg._top(xp, adj, k)
        cutoff = xp.take_along_axis(adj, pick[:, -1:], -1)
        paid = mg.membership(pick, e, xp=xp)
        if carry:
            part = xp.where(active[rows], xp.maximum(0., z - cutoff), 0.)
            part = xp.minimum(part, remaining)
        else:
            part = 0.
        spend = xp.where(paid, remaining, part)
        charges.append(xp.take_along_axis(spend, native[rows], -1))
        chosen.append(pick)
        remaining = remaining - spend
    ids = xp.stack(chosen, axis=1).reshape(n, k)
    return Decision(_ordered(keys, ids, xp), native, xp.stack(charges, axis=1).reshape(n, k))


def omission(keys, scores, resident, k, price, width, *, power=1, carry=True, xp=np):
    """Rent a missing native weight until the next rent would exceed the price.

    With power=1 the rent is the missing native probability, a lower bound
    on the resulting TV. Power=2 uses its square. No per-row TV guarantee.
    Binary retention needs at least k residents. Device callers supply
    nonnegative finite scores and positive mass on every native set.
    """
    _check(keys, resident, k, width, price, xp)
    if (type(power) is not int or power not in (1, 2) or type(carry) is not bool
            or scores.shape != keys.shape):
        raise ValueError("expected power one or two, boolean carry and aligned scores")
    if xp is np and (not np.isfinite(scores).all() or (scores < 0).any()
                     or scores.dtype not in (np.float32, np.float64)):
        raise ValueError("expected finite nonnegative mixing scores")
    n, e = keys.shape
    native = mg._top(xp, keys, k)
    active = mg.membership(native, e, xp=xp)
    raw = xp.where(active, scores, 0.)
    total = xp.sum(xp.take_along_axis(scores, native, axis=1), axis=1, keepdims=True)
    if xp is np and (not np.isfinite(total).all() or (total <= 0).any()):
        raise ValueError("native mass must be positive and finite")
    rent = xp.where(resident, 0., raw / total)
    if power == 2:
        rent = rent * rent
    block = rent.reshape(-1, width, e)
    if carry:
        cumulative = xp.cumsum(block, axis=1)
    elif xp is np:
        cumulative = np.maximum.accumulate(block, axis=1)
    else:
        cumulative = xp.cummax(block, axis=1)
    take = cumulative.reshape(n, e) > float(price)
    ids = mg._top(xp, xp.where(resident | (active & take), keys, -float("inf")), k)
    # In the additive model an offline scheduler pays min(total rent, price).
    # Charge increments of this lower bound, even for the no-carry ablation.
    prefix = cumulative if carry else xp.cumsum(block, axis=1)
    clipped = xp.minimum(prefix, float(price))
    prev = xp.concatenate([xp.zeros_like(clipped[:, :1]), clipped[:, :-1]], axis=1)
    charge = xp.take_along_axis((clipped-prev).reshape(n, e), native, -1)
    return Decision(ids, native, charge)


def certificate(keys, resident, result, price, width):
    """Independent CPU check of the key-loss lower bound, one value per block.

    For each row minimize key loss plus the distributed charge on selected
    experts. Each cold expert's charges sum to at most its price within a
    block, so the sum of row minima lower-bounds every offline schedule.
    """
    n, e = keys.shape
    ids, native, charge = result
    k = native.shape[1]
    _check(keys, resident, k, width, price, np)
    if (native.shape != (n, k) or ids.shape != native.shape or charge.shape != native.shape
            or native.dtype.kind not in "iu" or ids.dtype.kind not in "iu"
            or not np.array_equal(native, mg._top(np, keys, k))
            or (ids < 0).any() or (ids >= e).any() or not np.isfinite(charge).all()
            or (charge < 0).any() or np.any(charge[resident[native]] != 0)):
        raise ValueError("malformed decision or charges")
    allowed = resident | mg.membership(native, e)
    picked = mg.membership(ids, e)
    if np.any(picked & ~allowed) or np.any(picked.sum(1) != k):
        raise ValueError("invalid selection")
    toll = np.zeros((n, e), np.float64)
    np.put_along_axis(toll, native, charge, axis=1)
    spent = toll.reshape(-1, width, e).sum(1)
    if np.any(spent > price + 4*np.finfo(keys.dtype).eps*width*price):
        raise ValueError("expert overspent its price")
    # Never let rounding of accumulated charges invalidate a lower bound.
    # Discount any excess from the dual value even if that ID was unused.
    excess = np.maximum(spent - price, 0.).sum(1)
    adj = np.where(allowed, keys.astype(np.float64)-toll, -np.inf)
    best = np.partition(adj, -k, axis=1)[:, -k:].sum(1)
    target = np.take_along_axis(keys, native, -1).sum(1, dtype=np.float64)
    selected = np.take_along_axis(keys, ids, -1).sum(1, dtype=np.float64)
    lower = (target-best).reshape(-1, width).sum(1) - excess
    loss = (target-selected).reshape(-1, width).sum(1)
    loads = (picked.reshape(-1, width, e).any(1) & ~resident).sum(1)
    return dict(lower=lower, key_loss=loss, loads=loads, objective=loss+price*loads)
