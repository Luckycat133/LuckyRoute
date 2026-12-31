"""Causal purchases for an additive omission loss on a fixed gate trajectory.

All guarantees concern fee times first uses plus omitted nonnegative charges.
They do not concern the coupled score objective or an autoregressive rollout.
Draws are explicit inputs, so a caller can replay a frozen set of choices.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np

from . import finite_price
from . import mass_guard as mg
from . import priced_reuse as priced


class Purchases(NamedTuple):
    before: np.ndarray  # unpaid probability before this position
    after: np.ndarray   # unpaid probability after this position
    conditional: np.ndarray  # buy probability given no earlier purchase


def _allowance(s, left, r):
    """Maximum cumulative expected rent compatible with all future offers.

    s is cumulative offered rent capped at 1. The argument left includes
    only future rows and must be positive. The r-competitive cost constraint
    at the current prefix is checked separately.
    """
    m = (1-(1-s)/left)**left
    return np.maximum(0., r*(1+s-m)-1)


def _project(q, s, rent, c, left, r, buy):
    """Project a proposed purchase onto the exact viable survival interval."""
    total = np.minimum(1., s+c)
    # Computing the purchase *increment* rather than subtracting two
    # nearly equal survival probabilities protects small positive hazards.
    slack = np.maximum(0., r*total-(rent+(1-q)+c*q))
    allowed = np.divide(slack, 1-c, out=q.copy(), where=c < 1.)
    high = q.copy()
    if left:
        surplus = np.maximum(0., _allowance(total, left, r)-rent)
        np.divide(surplus, c, out=high, where=c > 0.)
    required = np.maximum(0., q-high)
    if np.any((required-allowed)*(1-c) > 5.e-13):
        raise ArithmeticError("no feasible probability at the requested ratio")
    amount = np.where((c >= 1.) | buy, np.minimum(q, allowed), required)
    return np.divide(amount, q, out=np.zeros_like(q), where=q > 0.)


def _width(width):
    if type(width) is not int or not 1 <= width <= 64:
        raise ValueError("expected an integer block width from 1 through 64")


def ratio(width):
    """Tight expected factor for nonnegative offers against an oblivious input."""
    _width(width)
    return 1 / (1 - Fraction(width-1, width)**width)


@lru_cache(maxsize=64)
def deterministic_ratio(width):
    """Round the positive root of sum_{j=1}^width R^-j = 1 upward."""
    _width(width)
    return finite_price.schedule(1, width).ratio


def _rates(costs, fee, width, mode, *, positions=None, experts=None, advice=None):
    _width(width)
    if (isinstance(fee, (bool, np.bool_)) or not isinstance(fee, (int, float, np.integer, np.floating))
            or not math.isfinite(fee) or fee < 0
            or mode not in ("random", "deterministic", "cumulative", "delay", "project", "proposal", "single")):
        raise ValueError("invalid fee or policy")
    data = np.asarray(costs)
    if (data.ndim != 3 or data.shape[1] != width or not data.size
            or data.dtype.kind not in "fiu" or not np.isfinite(data).all() or (data < 0).any()):
        raise ValueError("expected nonnegative offers in complete blocks")
    data = data.astype(np.float64, copy=False)
    if (mode == "proposal" and advice is None) or (
            advice is not None and (mode not in ("project", "proposal") or not isinstance(advice, np.ndarray)
                                    or advice.shape != data.shape or advice.dtype != np.bool_)):
        raise ValueError("expected boolean purchase advice for the projection policy")
    blocks, _, size = data.shape
    if positions is None:
        experts = size
    elif (type(experts) is not int or experts < size or positions.shape != data.shape
          or positions.dtype.kind not in "iu" or np.min(positions) < 0
          or np.max(positions) >= experts or np.any(np.diff(np.sort(positions), axis=-1) == 0)):
        raise ValueError("expected distinct in-range expert columns on each row")

    # State indexed by original expert ID. The input columns may change every
    # row. Omitted columns cost zero and keep their past state.
    unpaid = np.ones((blocks, experts))
    spent = np.zeros_like(unpaid) if mode != "random" else None
    rent = np.zeros_like(unpaid) if mode in ("delay", "project") else None
    before, after, conditional = (np.empty_like(data) for _ in range(3))
    r = float(deterministic_ratio(width) if mode == "deterministic" else ratio(width))
    for t in range(width):
        idx = (np.arange(blocks)[:, None], positions[:, t]) if positions is not None else (...,)
        q = unpaid[idx]
        cost = data[:, t]
        if fee == 0:
            chance = np.ones_like(cost)
        elif mode == "proposal":
            chance = (advice[:, t] & (cost > 0)).astype(float)
        elif mode == "single":
            chance = (cost > fee).astype(float)
        elif mode == "random":
            # q_next = max(0, (q - r*c)/(1-c)) for c < 1, zero otherwise.
            # Compute the conditional hazard directly to avoid 1 - (1 - eps).
            c = np.minimum(cost, fee) / fee
            certain = (q <= r*c)
            prob = np.divide((r-q)*c, (1-c)*q, out=np.ones_like(c), where=~certain)
            chance = np.minimum(prob, 1.)
        elif mode == "deterministic":
            # r*c + (r-1)*sum(prior offers) >= fee. Cap each offer
            # before division so finite, very small fees are also valid.
            c = np.minimum(cost, fee) / fee
            chance = (r*c + (r-1)*spent[idx] >= 1.).astype(float)
            spent[idx] += c
        elif rent is not None:
            c = np.minimum(cost, fee) / fee
            if mode == "delay":
                buy = False
            elif advice is not None:
                buy = advice[:, t]
            else:
                # Default proposal is the finite deterministic rule. Keep its
                # *uncapped* historical offers even if the projection delayed it.
                d = float(deterministic_ratio(width))
                buy = d*c + (d-1)*spent[idx] >= 1.
            chance = _project(q, np.minimum(1., spent[idx]), rent[idx], c, width-1-t, r, buy)
            # No offer means the expert may be absent from the native set.
            chance = np.where(c > 0, chance, 0.)
            rent[idx] += c*q*(1-chance)
            spent[idx] += c
        else:
            # The strict inequality is the original two-competitive rule.
            spent[idx] += cost
            chance = (spent[idx] > fee).astype(float)
        before[:, t] = q
        conditional[:, t] = np.where(q > 0, chance, 0.)
        unpaid[idx] = q * (1-chance)
        after[:, t] = unpaid[idx]
    return Purchases(before, after, conditional)


def survival(costs, fee, width, *, mode="random", advice=None):
    """Probability of remaining unpaid. Dense input has shape (blocks, width, experts)."""
    return _rates(costs, fee, width, mode, advice=advice).after


def _uniform(draws, shape):
    u = np.asarray(draws)
    if (u.shape != shape or u.dtype.kind not in "fiu" or not np.isfinite(u).all()
            or (u < 0).any() or (u >= 1).any()):
        raise ValueError("expected one uniform in [0,1) at each draw location")
    return u.astype(float, copy=False)


def systematic(probabilities, offsets):
    """Round in column order, preserving each marginal with a fresh offset per row.

    Each prefix gets floor(sum(p) + offset) ones in exact arithmetic. Carry the
    fractional part only, to keep endpoints 0 and 1 exact even at a large rank.
    """
    p = np.asarray(probabilities)
    if (p.ndim < 1 or not p.size or p.dtype.kind not in "fiu" or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()):
        raise ValueError("expected a nonempty array of probabilities")
    u = _uniform(offsets, p.shape[:-1])
    result = np.empty_like(p, dtype=bool)
    for j, value in enumerate(np.moveaxis(p.astype(float, copy=False), -1, 0)):
        buy = u >= 1-value
        result[..., j] = buy
        u = np.where(buy, u-(1-value), np.minimum(u+value, np.nextafter(1., 0.)))
    return result


def draw(plan, native, weights, experts, draws, *, balanced):
    """Return a cold purchase mask, true only on first use. Rows are native shortlists.

    Sort conditional hazards by descending weight before systematic rounding.
    Weights at a row must be available before the random draw for that row.
    """
    shape = native.shape
    if (len(shape) != 3 or type(balanced) is not bool or not native.size
            or type(experts) is not int or native.dtype.kind not in "iu"
            or np.min(native) < 0 or np.max(native) >= experts
            or np.any(np.diff(np.sort(native), axis=-1) == 0)
            or shape != weights.shape or (weights < 0).any() or not np.isfinite(weights).all()
            or any(x.shape != shape for x in plan)):
        raise ValueError("expected a matching purchase plan, weights and expert IDs")
    u = _uniform(draws, shape[:-1] if balanced else shape)
    picked = np.zeros((shape[0], experts), dtype=bool)
    new = np.empty_like(native, dtype=bool)
    for t in range(shape[1]):
        idx = (np.arange(shape[0])[:, None], native[:, t])
        p = np.where(picked[idx], 0., plan.conditional[:, t])
        if balanced:
            order = np.argsort(-weights[:, t], axis=1, kind="stable")
            mask = systematic(np.take_along_axis(p, order, axis=1), u[:, t])
            np.put_along_axis(new[:, t], order, mask, axis=1)
        else:
            new[:, t] = u[:, t] < p
        picked[idx] |= new[:, t]
    return new


def route(keys, scores, resident, k, fee, width, draws, *, power=1, balanced=True,
          mode="random", advice=None):
    """NumPy reference. One random number per block position, or k when independent."""
    priced._check(keys, resident, k, width, fee, np)
    if (scores.shape != keys.shape or scores.dtype not in (np.float32, np.float64)
            or not np.isfinite(scores).all() or (scores < 0).any()
            or type(power) is not int or power not in (1, 2)):
        raise ValueError("expected finite nonnegative scores and power one or two")
    n, e = keys.shape
    ids = mg._top(np, keys, k)
    g = np.take_along_axis(scores, ids, -1).astype(float)
    total = g.sum(axis=1, keepdims=True)
    if (total <= 0).any() or not np.isfinite(total).all():
        raise ValueError("native mass must be finite and positive")
    native = ids.reshape(-1, width, k)
    weight = (g/total).reshape(native.shape)
    costs = np.where(resident[native], 0., weight**power)
    plan = _rates(costs, fee, width, mode, positions=native, experts=e, advice=advice)
    new = draw(plan, native, weight, e, draws, balanced=balanced)
    pool = np.broadcast_to(resident, keys.shape).copy()
    # Only first purchases of native cold IDs create credit. A previously
    # purchased ID may reappear at a different rank, or be absent for a row.
    seen = np.zeros((len(native), e), dtype=bool)
    for t in range(width):
        idx = (np.arange(len(native))[:, None], native[:, t])
        seen[idx] |= new[:, t]
        pool[t::width][idx] |= seen[idx]
    return mg._top(np, np.where(pool, keys, -np.inf), k)
