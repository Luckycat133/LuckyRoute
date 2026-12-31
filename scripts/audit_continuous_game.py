#!/usr/bin/env python3
"""A continuous deterministic lower bound for finite-horizon expert pricing.

This is only the nested subgame. A convex piecewise-linear recurrence solves
it over all nonnegative losses, with exact rational arithmetic at each tested
ratio. A finite grid is useful as a separate, weaker check on the result.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import finite_price
from luckyroute._safety import atomic_write_text

ZERO, ONE = Fraction(0), Fraction(1)


def _line(y):
    return ((ZERO, Fraction(y)), (ONE, Fraction(y)))


def _lerp(left, right, x):
    return left[1]+(x-left[0])*(right[1]-left[1])/(right[0]-left[0])


def _at(curve, x):
    i = bisect_left(curve, (x,))
    if curve[i][0] == x:
        return curve[i][1]
    return _lerp(curve[i-1], curve[i], x)


def _push(curve, x, y):
    if len(curve) >= 2 and _lerp(curve[-2], curve[-1], x) == y:
        curve.pop()
    curve.append((x, y))


def _stoppable(curve, r):
    """Upper envelope with r*d. The other curve has slopes in [0,1)."""
    result = []
    for x, y in curve:
        if y < r*x:
            if result:
                a, b = result[-1]
                delta = b-r*a
                if delta:
                    meet = a+(x-a)*delta/(delta+r*x-y)
                    _push(result, meet, r*meet)
            else:
                raise ArithmeticError("negative stop intercept")
            _push(result, ONE, r)
            break
        _push(result, x, y)
    return tuple(result)


def _step(rent, buy):
    """Rent line A(s)+d-s meets 1+F(s) at a strictly increasing d(s)."""
    result = []
    for s in sorted({x for x, _ in rent} | {x for x, _ in buy}):
        value = ONE+_at(buy, s)
        d = s+value-_at(rent, s)
        if (not result and d != 0) or (result and result[-1][0] >= d):
            raise ArithmeticError("invalid equalising offer")
        if d >= ONE:
            _push(result, ONE, _lerp(result[-1], (d, value), ONE))
            return tuple(result)
        _push(result, d, value)
    raise ArithmeticError("continuation curve does not span [0,1]")


def curves(k, width, r):
    """Return the continue and full curves at a fixed rational trial ratio.

    d=1-min(1,sum of previous offers). Subtract r from the full curve
    to obtain the future online cost minus r times total offline cost.
    """
    if (type(k) is not int or type(width) is not int or not 1 <= k <= 64
            or not 1 <= width <= 16 or not isinstance(r, Fraction) or r < 1):
        raise ValueError("expected k in [1,64], width in [1,16] and a rational ratio >= 1")

    # Only states reachable from the root matter. Exact fractions at the
    # breakpoints can grow quickly, so keep at most two consecutive layers.
    previous = {}
    for n in range(width+1):
        current = {}
        for m in range(max(0, k-width+n), k+1):
            if n <= m or m == 0:
                a = _line(min(n, m))
            else:
                a = _step(previous[m][0], previous[m-1][1])
            current[m] = a, _stoppable(a, r)
        previous = current
    return previous[k]


def interval(k, width, bits=32):
    """Bracket the subgame threshold with rational endpoints."""
    if type(bits) is not int or not 1 <= bits <= 52:
        raise ValueError("precision must be an integer from 1 to 52")
    curves(k, width, ONE)
    if width <= k:
        return Fraction(width), Fraction(width)
    grid = 1 << bits
    lo, hi = k*grid, (k+1)*grid
    while hi-lo > 1:
        mid = (lo+hi)//2
        r = Fraction(mid, grid)
        value = curves(k, width, r)[1][-1][1]
        if value > r:
            lo = mid
        else:
            hi = mid
    lower, upper = Fraction(lo, grid), Fraction(hi, grid)
    if curves(k, width, lower)[1][-1][1] <= lower or curves(k, width, upper)[1][-1][1] != upper:
        raise ArithmeticError("invalid bracket")
    return lower, upper


def audit(k=6, widths=(1, 2, 4, 6, 7, 8, 16), bits=32):
    rows = []
    for w in widths:
        low, high = interval(k, w, bits)
        cap = finite_price.schedule(k, w).ratio
        if not low <= high or low > cap:
            raise ArithmeticError("lower bound exceeds feasible algorithm")
        rows.append(dict(width=w, lower=str(low), upper_nested=str(high),
                         lo=float(low), hi_nested=float(high), achievable=float(cap)))
    return dict(scope="Deterministic price objective. Only the lower endpoint applies "
                      "as a lower bound to general inputs. No model or timing data.",
                k=k, precision_bits=bits, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = json.dumps(audit(), indent=2, sort_keys=True)+"\n"
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")

