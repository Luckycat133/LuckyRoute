"""Exact offline comparator for a small priced block, with a witness selection.

This is an audit, not a routing policy. Restrict each row to its native
top-k plus all residents. Only repeated cold IDs couple the decisions.
All comparisons use the exact binary values supplied, including the fee.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import mass_guard as mg, priced_reuse as pricing


@dataclass(frozen=True)
class Optimum:
    cost: Fraction
    ids: np.ndarray
    repeated: int
    branches: int
    leaves: int


def solve(keys: np.ndarray, resident: np.ndarray, k: int, price: float, *, prepaid=()) -> Optimum:
    """Solve one complete block. Worst case exponential in repeated IDs.

    Once a repeated ID is purchased, using it at every native appearance
    is optimal. All remaining choices are independent across rows. Fold
    a cold singleton's fee into its key. If m purchased IDs appear at t,
    the best fillers are the first k-m entries of a fixed sorted list.

    Prepaid cold IDs are free only on native appearances. Treating them as
    residents would incorrectly authorize nonnative substitutions.
    Adding one more ID therefore displaces a weakly better filler as m
    increases. This gives lower and upper marginal bounds for pruning.
    """
    if (not isinstance(keys, np.ndarray) or not isinstance(resident, np.ndarray)
            or keys.ndim != 2 or not 1 <= keys.shape[0] <= 16 or type(k) is not int or not 1 <= k <= 16):
        raise ValueError("this offline audit expects one block with width and k in 1..16")
    width = len(keys)
    pricing._check(keys, resident, k, width, price, np)
    free = frozenset(prepaid)
    if any(isinstance(e, bool) or not isinstance(e, (int, np.integer))
           or not 0 <= e < keys.shape[1] or resident[e] for e in free):
        raise ValueError("prepaid IDs must correspond to cold experts")
    native = mg._top(np, keys, k).tolist()
    hot = mg._top(np, np.where(resident, keys, -np.inf), k).tolist()
    # The k leading residents suffice for every possible refill. A common
    # power-of-two denominator makes even close comparisons exact.
    raw = [{e: float(row[e]).as_integer_ratio() for e in set(x+h)}
           for row, x, h in zip(keys, native, hot)]
    p, q = float(price).as_integer_ratio()
    unit = max(q, max(d for row in raw for _, d in row.values()))
    fee = p*(unit//q)
    z = [{e: n*(unit//d) for e, (n, d) in row.items()} for row in raw]
    occurrences = {}
    for t, chosen in enumerate(native):
        for e in chosen:
            if not resident[e] and e not in free:
                occurrences.setdefault(e, []).append(t)
    shared = {e: times for e, times in occurrences.items() if len(times) > 1}
    fillers = []
    scores = []
    for row, x, h in zip(z, native, hot):
        values = {e: row[e] for e in h}
        values.update({e: row[e]-(0 if e in free else fee)
                       for e in x if not resident[e] and e not in shared})
        order = sorted(values, key=lambda e: (-values[e], e))[:k]
        fillers.append(order)
        scores.append([values[e] for e in order])
    native_sum = sum(row[e] for row, ids in zip(z, native) for e in ids)
    initial = native_sum - sum(map(sum, scores))
    best, winner, branches, leaves = initial, (), 0, 0

    def counts(indices):
        result = [0]*width
        for e in indices:
            for t in shared[e]:
                result[t] += 1
        return result

    def marginal(e, sizes, included=False):
        # If e is included in sizes, first remove it at every appearance.
        return sum(z[t][e] - scores[t][k-sizes[t]-1+int(included)] for t in shared[e]) - fee

    def search(chosen, candidates, cost):
        nonlocal best, winner, branches, leaves
        while candidates:
            small = counts(chosen)
            upper = {e: marginal(e, small) for e in candidates}
            candidates = tuple(e for e in candidates if upper[e] > 0)
            if not candidates or cost - sum(upper[e] for e in candidates) >= best:
                break
            large = counts(chosen+candidates)
            forced = next((e for e in candidates if marginal(e, large, included=True) >= 0), None)
            if forced is None:
                e = max(candidates, key=upper.__getitem__)
                rest = tuple(i for i in candidates if i != e)
                branches += 1
                search(chosen+(e,), rest, cost-upper[e])
                search(chosen, rest, cost)
                return
            chosen += (forced,)
            cost -= upper[forced]
            candidates = tuple(e for e in candidates if e != forced)
        leaves += 1
        if cost < best:
            best, winner = cost, chosen

    search((), tuple(sorted(shared)), initial)
    result = []
    for t, x in enumerate(native):
        bought = [e for e in x if e in winner]
        ids = bought + fillers[t][:k-len(bought)]
        result.append(sorted(ids, key=lambda e: (-z[t][e], e)))
    actual = {e for ids in result for e in ids if not resident[e] and e not in free}
    loss = native_sum - sum(row[e] for row, ids in zip(z, result) for e in ids)
    if loss < 0 or best != loss + len(actual)*fee:
        raise ArithmeticError("offline search and witness disagree")
    return Optimum(Fraction(best, unit), np.asarray(result, dtype=np.int32), len(shared), branches, leaves)

