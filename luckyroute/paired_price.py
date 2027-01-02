from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import numpy as np
from . import mass_guard as mg, priced_reuse as pricing

@dataclass(frozen=True)
class Schedule:
    k: int; ratio: Fraction
    @property
    def first(self): return self.k * self.ratio / (self.k + self.ratio)
    @property
    def cumulative(self): return self.ratio * (self.ratio - self.k)
    def verify(self):
        k, r = self.k, self.ratio
        if type(k) is not int or not 3 <= k <= 16 or not isinstance(r, Fraction) or not k < r < k + 1: raise ValueError("require 3 <= k <= 16 and k < R < k+1")
        d, x, z, slope = r - k, self.first, self.cumulative, k * (1 - 1 / r)
        if x < 1 or z - x < 1 or z > r or slope < k - 1: raise ValueError("reduction conditions do not hold")
        count = 0
        for h in (0, 1):
            m = k - h
            for l in range(k + 1):
                if not h and not l: continue
                for p in range(min(m, l) + 1):
                    pts = {x} | ({Fraction(0)} | ({z * (l - 1) / p} if p else set()) | ({z * (l - 1) / (p - 1)} if p > 1 else set()) if not h else set())
                    for a in sorted(pts):
                        if not 0 <= a <= x: continue
                        for b in ((l * z - p * a,) if l else (0, z - a, z)):
                            cash = k * h * (x - 1) + (1 - h) * slope * a + k * (l * (z - 1) - p * a) + (not l) * slope * b
                            for o in range(min(m - p, k - l) + 1):
                                if cash < (m - p - o) * max(0, a - d) + (k - l - o) * max(0, min(z, b) - d) + o * max(0, min(z, a + b) - d): raise ValueError(f"failed case {(h, l, p, o, a, b)}")
                                count += 1
        return count

@lru_cache(maxsize=16, typed=True)
def schedule(k):
    if type(k) is not int or not 3 <= k <= 16: raise ValueError("expected integer k from three through sixteen")
    grid, lo, hi = 1 << 32, k * (1 << 32), (k + 1) * (1 << 32)
    while hi - lo > 1:
        mid = (lo + hi) // 2; r = Fraction(mid, grid)
        if (r - k) * (k + r - 1) >= k + k * k / (k + r): hi = mid
        else: lo = mid
    res = Schedule(k, Fraction(hi, grid)); res.verify(); return res

def route(keys, resident, k, price, *, xp=np):
    plan, width = schedule(k), k + 2; pricing._check(keys, resident, k, width, price, xp); n, e = keys.shape
    native = mg._top(xp, keys, k); active = mg.membership(native, e, xp=xp)
    initial = xp.broadcast_to((~resident).astype(keys.dtype) * float(price), (n // width, e)); p = initial * float(plan.first / plan.ratio)
    choices, charges = [], []
    for t in range(width):
        rows = slice(t, n, width); z = keys[rows]; ids = mg._top(xp, xp.where(active[rows] | resident, z - p, -float("inf")), k); selected = mg.membership(ids, e, xp=xp)
        cutoff = xp.take_along_axis(xp.where(active[rows] | resident, z - p, -float("inf")), ids[:, -1:], -1)
        a = xp.where(selected, p, xp.where(active[rows], xp.minimum(p, xp.maximum(0., z - cutoff)), 0.))
        choices.append(ids); charges.append(xp.take_along_axis(a, native[rows], -1))
        if t == 0: prior, bought = a, selected; p = xp.where(selected, 0., initial * float(plan.cumulative / plan.ratio) - prior)
        elif t == 1: p = xp.where(selected | bought, 0., xp.maximum(0., initial - prior - a) / k)
        else: p = xp.where(selected, 0., p)
    return pricing.Decision(pricing._ordered(keys, xp.stack(choices, axis=1).reshape(n, k), xp), native, xp.stack(charges, axis=1).reshape(n, k))
