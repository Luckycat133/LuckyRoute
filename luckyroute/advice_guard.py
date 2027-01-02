from __future__ import annotations
from fractions import Fraction
from typing import NamedTuple
import numpy as np
from . import finite_price, mass_guard as mg, priced_reuse as pricing

class Result(NamedTuple):
    decision: pricing.Decision; accepted: np.ndarray; slack: np.ndarray

def _coefficients(plan):
    h, reverse = Fraction(0), []
    for beta, gamma in reversed(plan.factors):
        den = 1 - beta * h
        reverse.append((float(beta), float(1 - beta), float((1 - h) / den), float(1 / den), float(1 / gamma)))
        h += den / gamma
    return reversed(reverse)

def route(keys, resident, k, price, width, proposals=None, *, flat=False):
    pricing._check(keys, resident, k, width, price, np)
    plan = finite_price.schedule(k, width, flat=flat); ratio = float(plan.ratio); n, e = keys.shape
    z = keys.astype(np.float64, copy=False); native = mg._top(np, z, k); active = mg.membership(native, e); allowed = active | resident
    if proposals is not None:
        if not isinstance(proposals, np.ndarray) or proposals.shape != (n, k) or proposals.dtype.kind not in "iu" or (proposals < 0).any() or (proposals >= e).any(): raise ValueError("expected exactly k proposed IDs per row")
        proposed = mg.membership(proposals, e)
        if (proposed & ~allowed).any() or (proposed.sum(1) != k).any(): raise ValueError("proposed IDs must be distinct and eligible")
    u = np.broadcast_to((~resident) * float(price), (n // width, e)); gap = np.zeros_like(u); budget = np.zeros(n // width, dtype=np.float64)
    slack, accepted = np.empty(n), np.zeros(n, dtype=bool); ids = np.empty_like(native); ledger = np.empty(native.shape, dtype=np.float64)
    for t, (beta, complement, scale, factor, minimum) in enumerate(_coefficients(plan)):
        rows = slice(t, n, width); values, mask = z[rows], allowed[rows]
        p = np.clip(scale * u - factor * gap, minimum * u, np.maximum(0., u - gap))
        adjusted = np.where(mask, values - p, -np.inf); support = mg._top(np, adjusted, k); charged = np.take_along_axis(adjusted, support, -1)
        a = np.where(active[rows], np.clip(values - charged[:, -1:], 0., p), 0.)
        ledger[rows] = np.take_along_axis(a, native[rows], -1); target = np.take_along_axis(values, native[rows], -1)
        old, budget = budget, budget + ratio * np.maximum(0., (target - charged).sum(1))
        best = mg._top(np, np.where(mask, values - u + beta * a, -np.inf), k)
        cost = lambda pick: (target - np.take_along_axis(values, pick, -1)).sum(1) + np.where(mg.membership(pick, e), u, beta * a).sum(1)
        if proposals is not None:
            offered = proposals[rows].astype(native.dtype, copy=False); accepted[rows] = cost(offered) <= budget; best = np.where(accepted[rows, None], offered, best)
        ids[rows] = best; spent = cost(best)
        guard = 128 * np.finfo(float).eps * k * width * ratio * (float(price) + np.maximum(np.abs(target).max(1), np.abs(charged).max(1)))
        if not np.isfinite(spent + budget).all(): raise ArithmeticError("invalid cost certificate")
        floor = old if proposals is None else 0.
        if np.any(spent + floor > budget + guard): raise ArithmeticError("insufficient local budget")
        budget = np.maximum(floor, budget - spent); slack[rows] = budget; chosen = mg.membership(best, e)
        u, gap = np.where(chosen, 0., np.maximum(0., u - beta * a)), np.where(chosen, 0., gap + complement * a)
    return Result(pricing.Decision(pricing._ordered(z, ids, np), native, ledger), accepted, slack)
