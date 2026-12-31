"""Offline bounds for prefix-eligible reranking under individual key floors."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .verification import _inputs, required_cold


def _exact_values(row):
    """Represent binary keys as integers with a common power-of-two denominator."""
    fractions = [float(v).as_integer_ratio() for v in row]
    scale = max(q for _, q in fractions)
    return [p * (scale // q) for p, q in fractions]


def compress(keys, first, hot, required, feasible):
    """Resolve one block, allowing a clairvoyant choice of which IDs to load.

    Each row can use only residents or requests already visible at its position.
    A candidate union works iff every restricted top-k reaches the first-pass
    score. Subset search is exponential in optional IDs, so a fixed work limit
    returns an interval, with equality only for a certified optimum.
    """
    x, a, resident, requested = _inputs(np.asarray(keys)[None], np.asarray(first)[None], hot)
    _, b, _, chosen = _inputs(x, np.asarray(feasible)[None], resident)
    if b.shape != a.shape:
        raise ValueError("feasible witness has a different k")
    required = np.asarray(required)
    if (required.shape != resident.shape or required.dtype != np.bool_ or
            (required & ~required_cold(x, a, resident, prefix=True)[0]).any()):
        raise ValueError("required IDs lack prefix witnesses")
    visible = np.logical_or.accumulate(requested[0], axis=0)
    if (chosen[0] & ~(visible | resident)).any():
        raise ValueError("witness uses an ineligible expert")
    optional = np.flatnonzero(visible[-1] & ~resident & ~required)
    used = chosen[0].any(axis=0)
    if (required & ~used).any():
        raise ValueError("witness contradicts the lower bound")
    extras = np.flatnonzero(used[optional]).tolist()
    k = a.shape[2]
    constraints = []
    for row, proposal, witness, seen in zip(x[0], a[0], b[0], visible):
        z = _exact_values(row)
        target = sum(z[e] for e in proposal)
        if sum(z[e] for e in witness) < target:
            raise ValueError("witness misses the score floor")
        # The best k free entries suffice even after optional entries are added.
        free = sorted((z[e] for e in np.flatnonzero(resident | (required & seen))), reverse=True)[:k]
        if len(free) < k or sum(free) < target:
            constraints.append((free, [z[e] if seen[e] else None for e in optional], target))
    return dict(base=int(required.sum()), optional=len(optional), witness=extras,
                k=k, constraints=constraints)


def solve(problem, *, max_subsets=50000):
    """Enumerate residual unions by size. A work limit returns a certified interval."""
    if type(max_subsets) is not int or max_subsets < 0:
        raise ValueError("max_subsets must be a non-negative integer")
    k, n, base = (problem[key] for key in ("k", "optional", "base"))
    witness, constraints = problem["witness"], problem["constraints"]
    if (any(type(v) is not int for v in (k, n, base)) or min(n, base) < 0 or k < 1
            or any(type(j) is not int or not 0 <= j < n for j in witness)
            or len(set(witness)) != len(witness)):
        raise ValueError("invalid residual geometry")
    for free, extra, target in constraints:
        if (len(extra) != n or len(free) > k or type(target) is not int
                or any(type(z) is not int for z in free)
                or any(z is not None and type(z) is not int for z in extra)):
            raise ValueError("invalid residual constraint")
    examined = 0
    upper = base + len(witness)

    def result(lo, hi):
        return dict(lower=lo, upper=hi, examined=examined, optional=n)

    def meets(subset):
        for free, extra, target in constraints:
            scores = free + [extra[i] for i in subset if extra[i] is not None]
            if len(scores) < k or sum(sorted(scores, reverse=True)[:k]) < target:
                return False
        return True

    if not meets(witness):
        raise ValueError("infeasible upper bound")
    for r in range(len(witness)):
        for subset in combinations(range(n), r):
            if examined >= max_subsets:
                return result(base + r, upper)
            examined += 1
            if meets(subset):
                return result(base + r, base + r)
    return result(upper, upper)


def oracle(keys, first, hot, required, feasible, *, max_subsets=50000):
    """Bound one block with the same method used for exported constraints."""
    return solve(compress(keys, first, hot, required, feasible), max_subsets=max_subsets)
