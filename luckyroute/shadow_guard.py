"""Preserve a causal reference cost on every prefix of a fixed-key block.

No counterfactual model forwards are implied. The reference and proposal
use the same row keys and fixed residents. Their ledgers are independent.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import mass_guard as mg, priced_reuse as pricing


class Projection(NamedTuple):
    ids: np.ndarray
    retained: np.ndarray
    objective: np.ndarray
    reference: np.ndarray
    liability: np.ndarray


def _project(values, chargeable, target, allowed, proposed, budget, repair):
    """Find an admissible set retaining as many proposed IDs as possible."""
    k = target.shape[1]
    price, prev_loss, count_paid, ceiling = budget
    adjusted = np.where(allowed, values-price*chargeable, -np.inf)

    def spend(ids, rows):
        # Compare the same aggregate expression on both sides. Cancelling
        # prior cost from the ceiling can reject an identical proposal.
        key_loss = (target[rows]-np.take_along_axis(values[rows], ids, -1)).sum(1)
        new = np.take_along_axis(chargeable[rows], ids, -1).sum(1)
        return (prev_loss[rows]+key_loss)+price*(count_paid[rows]+new)

    result = proposed.copy()
    reject = spend(result, slice(None)) > ceiling
    if not reject.any():
        return result
    best = mg._top(np, adjusted[reject], k)
    result[reject] = best
    if not repair or k == 1:
        return result

    # At fixed overlap the cheapest combination takes a prefix of each
    # list. A row may have fewer than k eligible non-proposal IDs.
    rows = np.flatnonzero(reject)
    subset = adjusted[rows]
    own = mg.membership(proposed[rows], subset.shape[1])
    same = mg._top(np, np.where(own, subset, -np.inf), k)
    other = mg._top(np, np.where(own, -np.inf, subset), k)
    count = (allowed[rows] & ~own).sum(1)
    for kept in range(1, k):
        alt = np.concatenate((same[:, :kept], other[:, :k-kept]), axis=1)
        valid = count >= k-kept
        alt.sort(axis=1)
        feasible = valid & (spend(alt, rows) <= ceiling[rows])
        result[rows[feasible]] = alt[feasible]
    return result


def route(keys, resident, k, price, width, reference, proposals, *,
          ratio=1., repair=True, extra_budget=None):
    """Project eligible proposals against a prefix budget from a reference.

    The optional repair maximizes current overlap subject to the budget.
    It does not optimize future overlap or model quality. The reference and
    proposals must both be causal for the resulting policy to be causal.
    An optional nondecreasing per-block allowance caps excess cost a second
    time. Use the unspent budget of the minimum-cost reference to retain
    both its finite worst-case guarantee and a pointwise ratio to it.
    """
    pricing._check(keys, resident, k, width, price, np)
    if (isinstance(ratio, (bool, np.bool_))
            or not isinstance(ratio, (int, float, np.floating, np.integer))
            or not math.isfinite(ratio) or ratio < 1 or type(repair) is not bool):
        raise ValueError("expected a finite ratio >=1 and a boolean repair flag")
    z = keys.astype(np.float64, copy=False)
    n, e = z.shape
    if extra_budget is not None:
        if (not isinstance(extra_budget, np.ndarray) or extra_budget.shape != (n,)
                or extra_budget.dtype.kind != "f" or not np.isfinite(extra_budget).all()
                or (extra_budget < 0).any()
                or (np.diff(extra_budget.reshape(-1, width), axis=1) < 0).any()):
            raise ValueError("the allowance must be finite, nonnegative and nondecreasing per block")
    native = mg._top(np, z, k)
    allowed = mg.membership(native, e) | resident

    def validate(ids):
        if (not isinstance(ids, np.ndarray) or ids.shape != (n, k) or ids.dtype.kind not in "iu"
                or (ids < 0).any() or (ids >= e).any()):
            raise ValueError("expected k IDs on every row")
        mask = mg.membership(ids, e)
        if (mask & ~allowed).any() or (mask.sum(1) != k).any():
            raise ValueError("expert IDs must be eligible and distinct")
        return mask

    ref, prop = validate(reference), validate(proposals)
    reference, proposals = np.sort(reference, axis=1), np.sort(proposals, axis=1)
    seen = np.zeros((n//width, e), dtype=bool)
    bought = np.zeros_like(seen)
    loss, ref_loss = np.zeros(n//width), np.zeros(n//width)
    chosen = np.empty_like(native)
    kept = np.empty(n, dtype=np.int64)
    actual, baseline, reserve = np.empty(n), np.empty(n), np.empty(n)
    target = np.take_along_axis(z, native, -1)
    for t in range(width):
        sl = slice(t, n, width)
        x = z[sl]
        seen |= ref[sl] & ~resident
        ref_loss += (target[sl]-np.take_along_axis(x, reference[sl], -1)).sum(1)
        baseline[sl] = ref_loss+price*seen.sum(1)
        # The shadow has actually paid for 'seen'. To be able to follow it
        # later, account for every expert in the union with our own purchases.
        union = seen | bought
        ceiling = ratio*baseline[sl]
        if extra_budget is not None:
            ceiling = np.minimum(ceiling, baseline[sl]+extra_budget[sl])
        budget = price, loss, union.sum(1), ceiling
        ids = _project(x, ~(resident | union), target[sl], allowed[sl], proposals[sl], budget, repair)
        ids.sort(axis=1)
        chosen[sl] = ids
        kept[sl] = np.take_along_axis(prop[sl], ids, -1).sum(1)
        bought |= mg.membership(ids, e) & ~resident
        loss += (target[sl]-np.take_along_axis(x, ids, -1)).sum(1)
        actual[sl] = loss+price*bought.sum(1)
        reserve[sl] = price*(seen & ~bought).sum(1)
        scale = np.maximum(np.abs(target[sl]).max(1), np.abs(baseline[sl]))
        eps = 64*np.finfo(float).eps*ratio*k*width*(scale+price)
        if (not np.isfinite(actual[sl]+ceiling).all()
                or (actual[sl]+reserve[sl] > ceiling+eps).any()):
            raise ArithmeticError("invalid shadow cost")
    return Projection(pricing._ordered(z, chosen, np), kept, actual, baseline, reserve)

