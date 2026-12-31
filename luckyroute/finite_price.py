"""Horizon-dependent prices for a causal block of top-k selections.

Ground truth cost = native key loss + one fee per distinct cold selection.
The guarantee is for real arithmetic and fixed keys. It makes no assumption
about what a later layer does with the selected experts. See the separate
CPU audit for offline values, numerical checks and a deterministic lower bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from . import mass_guard as mg, priced_reuse as pricing


@dataclass(frozen=True)
class Schedule:
    ratio: Fraction
    # (deposit multiplier on omissions, multiplier on purchase-row charges)
    factors: tuple[tuple[Fraction, Fraction], ...]

    def verify(self, k: int) -> Fraction:
        """Check local cost inequalities and the total dual spend with rationals."""
        if type(k) is not int or k < 1 or not self.factors:
            raise ValueError("invalid rank or horizon")
        h = Fraction(0)
        for beta, gamma in reversed(self.factors):
            if (not 0 <= beta <= 1 or gamma < 1 or 1+k*beta > self.ratio
                    or gamma+(k-1)*beta > self.ratio):
                raise ValueError("insufficient row budget")
            # Each charge a is at most u/gamma on remaining balance u.
            # Even allowing future charges after a purchase is an upper bound.
            h += (1-beta*h)/gamma
            if h > 1:
                raise ValueError("a cold ID could overspend its fee")
        return h


@lru_cache(maxsize=256, typed=True)
def schedule(k: int, width: int, *, flat: bool = False) -> Schedule:
    """Exact feasible coefficients. Round the time-dependent ratio up on a dyadic grid."""
    if (type(k) is not int or k <= 0 or type(width) is not int
            or not 1 <= width <= 64 or type(flat) is not bool):
        raise ValueError("expected positive k and horizon 1..64")
    if flat:
        # Half of each omitted charge is deducted from the effective price.
        beta = 1-Fraction(1, 2**width)
        plan = Schedule(1+k*beta, ((beta, 2*beta),)*width)
    elif width <= k:
        plan = Schedule(Fraction(width), ((Fraction(0), Fraction(width)),)*width)
    else:
        # Final k rows spend at most k/R of the remaining balance.
        # At earlier rows gamma=1+beta, so h <- (1+h)/(1+beta).
        def fits(ratio):
            b = (ratio-1)/k
            # Equivalent to iterating h from k/R for width-k steps.
            # h_end = 1/b + (k/R - 1/b) / (1+b)**(width-k)
            return (1-b)*(1+b)**(width-k) <= 1-b*k/ratio

        grid = 1 << 32
        lo, hi = k*grid, (k+1)*grid
        while hi-lo > 1:
            mid = (hi+lo)//2
            if fits(Fraction(mid, grid)):
                hi = mid
            else:
                lo = mid
        r = Fraction(hi, grid)
        beta = (r-1)/k
        plan = Schedule(r, ((beta, 1+beta),)*(width-k) + ((Fraction(0), r),)*k)
    plan.verify(k)
    return plan


def route(keys, resident, k, price, width, *, flat=False, xp=np):
    """Select on current keys. Reuse a prior purchase at zero effective price.

    An unpurchased ID tracks a balance u, initially the common fee. Charge
    p = u/gamma on selection. For an omission charge only enough to keep
    the ID below the cutoff and deduct beta times that charge from u.
    """
    pricing._check(keys, resident, k, width, price, xp)
    plan = schedule(k, width, flat=flat)
    n, e = keys.shape
    native = mg._top(xp, keys, k)
    active = mg.membership(native, e, xp=xp)
    balance = xp.broadcast_to((~resident).astype(keys.dtype) * float(price), (n//width, e))
    choices, charges = [], []
    for t, (beta, gamma) in enumerate(plan.factors):
        rows = slice(t, n, width)
        z = keys[rows]
        p = balance / float(gamma)
        adjusted = xp.where(active[rows] | resident, z-p, -float("inf"))
        ids = mg._top(xp, adjusted, k)
        selected = mg.membership(ids, e, xp=xp)
        cutoff = xp.take_along_axis(adjusted, ids[:, -1:], -1)
        omit = xp.where(active[rows], xp.minimum(p, xp.maximum(0., z-cutoff)), 0.)
        a = xp.where(selected, p, omit)
        choices.append(ids)
        charges.append(xp.take_along_axis(a, native[rows], -1))
        balance = xp.where(selected, 0., xp.maximum(0., balance-float(beta)*omit))
    ids = xp.stack(choices, axis=1).reshape(n, k)
    return pricing.Decision(pricing._ordered(keys, ids, xp), native, xp.stack(charges, axis=1).reshape(n, k))

