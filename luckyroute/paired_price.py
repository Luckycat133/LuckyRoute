"""A joint certificate for the first two rows of a width k+2 block.

For every k the rational checks run before a schedule is returned. No
floating-point optimizer or grid approximation is used in the proof. The
routing implementation uses the input precision and exposes all charges
for an independent, instance-specific certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from . import mass_guard as mg, priced_reuse as pricing


@dataclass(frozen=True)
class Schedule:
    k: int
    ratio: Fraction

    @property
    def first(self):
        return self.k*self.ratio/(self.k+self.ratio)

    @property
    def cumulative(self):
        return self.ratio*(self.ratio-self.k)

    def verify(self):
        """Return the number of nontrivial inequalities checked exactly."""
        k, r = self.k, self.ratio
        if type(k) is not int or not 3 <= k <= 16 or not isinstance(r, Fraction) or not k < r < k+1:
            raise ValueError("require 3 <= k <= 16 and k < R < k+1")
        d, x, z, slope = r-k, self.first, self.cumulative, k*(1-1/r)
        if x < 1 or z-x < 1 or z > r or slope < k-1:
            raise ValueError("reduction conditions do not hold")
        count = 0
        # h: one or more first purchases. l: new purchases at row two.
        # p: second purchases from first omissions. o: shared omissions.
        for h in (0, 1):
            m = k-h
            for l in range(k+1):
                if not h and not l:
                    # Both rows rent. (u-d)+ <= (1-1/r)*u for u <= z.
                    continue
                for p in range(min(m, l)+1):
                    # If h=0 the first scaled loss a is free in [0,x].
                    # b=l*z-p*a. The caps change at b=z or a+b=z.
                    points = {x}
                    if not h:
                        points.add(Fraction(0))
                        if p:
                            points.add(z*(l-1)/p)
                        if p > 1:
                            points.add(z*(l-1)/(p-1))
                    for a in sorted(points):
                        if not 0 <= a <= x:
                            continue
                        # If l=0 then h=1 so only the second loss varies.
                        for b in ((l*z-p*a,) if l else (0, z-a, z)):
                            cash = (k*h*(x-1)+(1-h)*slope*a
                                    + k*(l*(z-1)-p*a)+(not l)*slope*b)
                            for o in range(min(m-p, k-l)+1):
                                required = ((m-p-o)*max(0, a-d)
                                            + (k-l-o)*max(0, min(z, b)-d)
                                            + o*max(0, min(z, a+b)-d))
                                if cash < required:
                                    raise ValueError(f"failed case {(h, l, p, o, a, b)}")
                                count += 1
        return count


@lru_cache(maxsize=16, typed=True)
def schedule(k):
    if type(k) is not int or not 3 <= k <= 16:
        raise ValueError("expected integer k from three through sixteen")
    grid = 1 << 32
    lo, hi = k*grid, (k+1)*grid
    while hi-lo > 1:
        mid = (lo+hi)//2
        r = Fraction(mid, grid)
        if (r-k)*(k+r-1) >= k+k*k/(k+r):
            hi = mid
        else:
            lo = mid
    result = Schedule(k, Fraction(hi, grid))
    result.verify()
    return result


def route(keys, resident, k, price, *, xp=np):
    plan = schedule(k)
    width = k+2
    pricing._check(keys, resident, k, width, price, xp)
    n, e = keys.shape
    native = mg._top(xp, keys, k)
    active = mg.membership(native, e, xp=xp)
    initial = xp.broadcast_to((~resident).astype(keys.dtype) * float(price), (n//width, e))
    p = initial * float(plan.first/plan.ratio)
    choices, charges = [], []
    for t in range(width):
        rows = slice(t, n, width)
        z = keys[rows]
        adj = xp.where(active[rows] | resident, z-p, -float("inf"))
        ids = mg._top(xp, adj, k)
        selected = mg.membership(ids, e, xp=xp)
        cutoff = xp.take_along_axis(adj, ids[:, -1:], -1)
        omit = xp.where(active[rows], xp.minimum(p, xp.maximum(0., z-cutoff)), 0.)
        a = xp.where(selected, p, omit)
        choices.append(ids)
        charges.append(xp.take_along_axis(a, native[rows], -1))
        if t == 0:
            # Rows one and two share a ceiling on cumulative charges.
            prior = a
            p = xp.where(selected, 0., initial*float(plan.cumulative/plan.ratio)-prior)
            bought = selected
        elif t == 1:
            # Split the remaining charge budget over the entire suffix.
            p = xp.where(selected | bought, 0., xp.maximum(0., initial-prior-a)/k)
        else:
            p = xp.where(selected, 0., p)
    ids = xp.stack(choices, axis=1).reshape(n, k)
    return pricing.Decision(pricing._ordered(keys, ids, xp), native, xp.stack(charges, axis=1).reshape(n, k))

