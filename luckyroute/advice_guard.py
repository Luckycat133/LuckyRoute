"""A causal acceptance test for arbitrary proposed expert sets.

For fixed gate inputs, native-or-resident eligibility and one fee per cold
expert, the finite-horizon competitive bound holds for every prefix in real
arithmetic. The test does not bound end-to-end language quality. This is a
NumPy audit implementation. Device code needs its own numerical validation.
"""
from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from . import finite_price, mass_guard as mg, priced_reuse as pricing


class Result(NamedTuple):
    decision: pricing.Decision
    accepted: np.ndarray
    slack: np.ndarray  # Unspent budget after the row, resets in each block.


def _coefficients(plan):
    # d: remaining dual budget. u: fee less prior reserves.
    # p = (d - h*u)/(1 - beta*h). Track u-d separately since beta
    # may be extremely close to 1 in the first rows of a long block.
    h = Fraction(0)
    reverse = []
    for beta, gamma in reversed(plan.factors):
        den = 1-beta*h
        reverse.append((float(beta), float(1-beta), float((1-h)/den),
                        float(1/den), float(1/gamma)))
        h += den/gamma
    return reversed(reverse)


def route(keys, resident, k, price, width, proposals=None, *, flat=False):
    """Apply an independent cost test to each proposed set on each row.

    Proposals can be supplied by a separate policy running on the same keys
    with its own payment ledger. To obtain a prefix-causal policy, that
    proposal source must itself be causal. Passing None always minimizes
    the immediate cost including deposits. Output order is by original key.
    """
    pricing._check(keys, resident, k, width, price, np)
    plan = finite_price.schedule(k, width, flat=flat)
    ratio = float(plan.ratio)
    n, e = keys.shape
    z = keys.astype(np.float64, copy=False)
    native = mg._top(np, z, k)
    active = mg.membership(native, e)
    allowed = active | resident
    if proposals is not None:
        if (not isinstance(proposals, np.ndarray) or proposals.shape != (n, k)
                or proposals.dtype.kind not in "iu" or (proposals < 0).any() or (proposals >= e).any()):
            raise ValueError("expected exactly k proposed IDs per row")
        proposed = mg.membership(proposals, e)
        if (proposed & ~allowed).any() or (proposed.sum(1) != k).any():
            raise ValueError("proposed IDs must be distinct and eligible")

    u = np.broadcast_to((~resident)*float(price), (n//width, e))
    gap = np.zeros_like(u)
    budget = np.zeros(n//width, dtype=np.float64)
    slack, accepted = np.empty(n), np.zeros(n, dtype=bool)
    ids = np.empty_like(native)
    ledger = np.empty(native.shape, dtype=np.float64)
    for t, (beta, complement, scale, factor, minimum) in enumerate(_coefficients(plan)):
        rows = slice(t, n, width)
        values, mask = z[rows], allowed[rows]
        # In exact arithmetic the largest feasible charge is in [u/gamma,d].
        p = np.clip(scale*u-factor*gap, minimum*u, np.maximum(0., u-gap))
        adjusted = np.where(mask, values-p, -np.inf)
        support = mg._top(np, adjusted, k)
        charged = np.take_along_axis(adjusted, support, -1)
        q = charged[:, -1:]
        a = np.where(active[rows], np.clip(values-q, 0., p), 0.)
        ledger[rows] = np.take_along_axis(a, native[rows], -1)
        target = np.take_along_axis(values, native[rows], -1)
        bound = np.maximum(0., (target-charged).sum(1))
        old = budget
        budget = old+ratio*bound

        # C(Y) = loss(Y) + sum_{Y} u + beta*sum_{omitted} a.
        # A direct minimizer is at least as safe as the support itself.
        best = mg._top(np, np.where(mask, values-u+beta*a, -np.inf), k)

        def cost(pick):
            take = mg.membership(pick, e)
            loss = (target - np.take_along_axis(values, pick, -1)).sum(1)
            return loss + np.where(take, u, beta*a).sum(1)

        if proposals is not None:
            offered = proposals[rows].astype(native.dtype, copy=False)
            accepted[rows] = cost(offered) <= budget
            best = np.where(accepted[rows, None], offered, best)
        ids[rows] = best
        spent = cost(best)
        magnitude = np.maximum(np.abs(target).max(1), np.abs(charged).max(1))
        guard = 128*np.finfo(float).eps*k*width*ratio*(float(price)+magnitude)
        if not np.isfinite(spent+budget).all():
            raise ArithmeticError("invalid cost certificate")
        # For the greedy minimizer C <= R*b on this row alone. Keep the
        # resulting allowance monotone even on equalities after rounding.
        floor = old if proposals is None else 0.
        if np.any(spent+floor > budget+guard):
            raise ArithmeticError("insufficient local budget")
        budget = np.maximum(floor, budget-spent)
        slack[rows] = budget
        chosen = mg.membership(best, e)
        u = np.where(chosen, 0., np.maximum(0., u-beta*a))
        gap = np.where(chosen, 0., gap+complement*a)
    result = pricing.Decision(pricing._ordered(z, ids, np), native, ledger)
    return Result(result, accepted, slack)

