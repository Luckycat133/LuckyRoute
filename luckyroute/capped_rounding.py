"""Expected and pathwise guarantees for additive, finite-horizon purchases.

One expert, unit purchase price. Offers are rent costs revealed before the
decision. Zero denotes absence. A purchase pays no rent on that row or later.
The expected guarantee assumes an input and advice independent of the draws.
The realized bound applies to every path in the support, even under shifts.

This is an exact, rational CPU reference. The batched replay has a separate
floating-point implementation restricted to pathwise bounds of at least two.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple


ZERO, ONE = Fraction(0), Fraction(1)


def _cost(value):
    if type(value) not in (int, Fraction) or value < 0:
        raise ValueError("use a nonnegative integer or Fraction")
    return Fraction(value)


class State(NamedTuple):
    left: int
    offered: Fraction = ZERO
    survival: Fraction = ONE
    rent: Fraction = ZERO

    @property
    def expected(self):
        return self.rent + 1 - self.survival


class Decision(NamedTuple):
    lower: Fraction  # minimum remaining probability of being unpaid
    upper: Fraction
    buy_if_unpaid: Fraction
    after: State


@dataclass(frozen=True)
class Game:
    width: int
    cap: Fraction
    limits: tuple[Fraction, ...]
    factor: Fraction
    witness: tuple[int, int, int]

    def start(self):
        return State(self.width)

    def step(self, state, offer, *, buy=True):
        """Project an eager or delayed purchase, without sampling the result.

        State is the distribution under a fixed prefix. Advance it regardless
        of the realized choice. The caller samples only for still-unpaid IDs.
        """
        if not isinstance(state, State) or type(state.left) is not int or not 1 <= state.left <= self.width:
            raise ValueError("expected a nonterminal state of this game")
        if type(buy) is not bool:
            raise ValueError("expected Boolean advice")
        n = state.left
        s, q, a, c = map(_cost, (*state[1:], offer))
        bound = self.cap-1 if self.cap >= 2 else self.limits[n]
        if (q > 1 or (q and s > bound) or a < q*s
                or a+1-q > self.factor*min(ONE, s)
                or (q and a+1 > self.factor*self.limits[n-1])):
            raise ValueError("invalid starting prefix")
        y = s+c
        # At the final row, no further purchase has to be affordable.
        limit = self.cap if n == 1 else (self.cap-1 if self.cap >= 2 else self.limits[n-1])
        if not c or not q:
            low = high = q
        elif c >= 1 or y > limit:
            low = high = ZERO
        elif y >= 1:
            # The offline optimum has saturated. An immediate purchase is
            # safe, but delaying can better preserve the proposed action.
            low = ZERO
            high = min(q, (self.factor-1-a)/c) if n > 1 else q
        elif self.cap*y < 1+s:
            low = high = q
        else:
            low = max(ZERO, (a+1-self.factor*y)/(1-c))
            high = q
            # Each future forced rental makes the expected test linear in
            # the new survival. The coefficient x-s includes this offer.
            for _, x, f in _tests(self.cap, self.limits, y, n-1):
                high = min(high, (self.factor*(1+x-f)-a-1)/(x-s))
        if not ZERO <= low <= high <= q:
            raise ArithmeticError("no compatible survival interval")
        remaining = low if buy else high
        after = State(n-1, y, remaining, a+c*remaining)
        if (after.expected > self.factor*min(ONE, y)
                or (remaining < q and 1+s > self.cap*min(ONE, y))
                or (remaining and y > limit)):
            raise ArithmeticError("violated a competitive bound")
        return Decision(low, high, 1-remaining/q if q else ZERO, after)


def _tests(cap, limits, s, n):
    """At most 2n-1 tests after j forced, m free and h spare positions.

    At cap < 2 fix m and write z = cap**(-j). The endpoint x and
    limits[n-m-j] are affine in z. The test slack is affine minus a
    nonnegative multiple of a convex power, hence smallest at j=0
    or h=0. For cap >= 2, h=0 dominates at each j.
    """
    x = s
    for j in range(n):
        for h in range(n if j == 0 and cap < 2 else 1):
            m = n-j-h
            yield (j, m, h), x, (1-(limits[h]-x)/m)**m
        x = max(x, (1+x)/cap)


def solve(width, cap):
    """Exact minimax expected ratio under the specified pathwise limit."""
    if type(width) is not int or not 1 <= width <= 64:
        raise ValueError("width must be an integer from 1 through 64")
    cap = _cost(cap)
    if cap < 1:
        raise ValueError("pathwise limit is impossible")
    return _solve(width, cap)


@lru_cache(maxsize=128)
def _solve(width, cap):
    limits = [ONE]
    for _ in range(width):
        limits.append(min(ONE, cap*limits[-1]-1))
        if limits[-1] < 0:
            raise ValueError("pathwise limit is impossible for this horizon")
    if cap <= 2:
        # A prefix of w-1 forced rentals and one unit offer is tight.
        factor = (cap-cap**(1-width))/(cap-1) if cap != 1 else ONE
        return Game(width, cap, tuple(limits), factor, (width-1, 1, 0))

    def value(j):
        x = (1-cap**(-j))/(cap-1)
        m = width-j
        return (1-(1-x)/m)**m/(1+x), (j, m, 0)

    # Log deficit is concave for real j >= 1. Search for the rightmost
    # maximizer there, then compare against the separate j=0 endpoint.
    left, right = min(1, width-1), width-1
    while left < right:
        mid = (left+right)//2
        if value(mid) <= value(mid+1):
            left = mid+1
        else:
            right = mid
    deficit, witness = max(value(0), value(left))
    return Game(width, cap, tuple(limits), 1/(1-deficit), witness)

