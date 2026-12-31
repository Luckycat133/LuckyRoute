"""Independent checks of the nested game, including all buy quantities."""
from fractions import Fraction as Q
from itertools import product

import pytest

from scripts import audit_continuous_game as game
from scripts import audit_price_game as grid


def _bellman(n, m, r, d):
    """For each linear segment test both endpoints and every intersection."""
    rent = game.curves(m, n-1, r)[1]
    purchase = [game.curves(j, n-1, r)[1] for j in range(1, m)]
    purchase.insert(0, ((Q(0), Q(0)), (Q(1), r)))
    cuts = sorted({d} | {s for line in [rent, *purchase] for s, _ in line if s <= d})

    def actions(s):
        return [d-s+game._at(rent, s),
                *(m-j+game._at(c, s) for j, c in enumerate(purchase))]

    # Stop or force a purchase by offering c>=1.
    best = max(r*d, min(actions(0)[1:]))
    for a, b in zip(cuts, cuts[1:]):
        left, right = actions(a), actions(b)
        best = max(best, min(left), min(right))
        for i, j in product(range(m+1), repeat=2):
            u, v = left[i]-left[j], right[i]-right[j]
            if u < 0 < v:
                best = max(best, min(actions(a-(b-a)*u/(v-u))))
    return best


@pytest.mark.parametrize("r", [Q(1), Q(5, 3), Q(25, 8), Q(19, 4)])
def test_all_actions_and_continuous_offers(r):
    for m, w in product(range(1, 5), range(2, 7)):
        cont, value = game.curves(m, w, r)
        for curve in (cont, value):
            slopes = [(b[1]-a[1])/(b[0]-a[0]) for a, b in zip(curve, curve[1:])]
            assert slopes == sorted(slopes)
            assert min(slopes) >= 0
            if curve is cont:
                assert max(slopes) < 1
        for d in {Q(0), Q(1, 3), Q(5, 8), Q(1), *(p[0] for p in value)}:
            assert _bellman(w, m, r, d) == game._at(value, d)


def test_single_id_root():
    # One ID gives the variable-rent ski game. Its width-n threshold
    # solves x^n = 1 + x + ... + x^(n-1).
    for w in range(2, 6):
        lo, hi = game.interval(1, w, 24)
        assert lo**w < sum(lo**i for i in range(w))
        assert hi**w >= sum(hi**i for i in range(w))
        assert hi-lo == Q(1, 2**24)


def test_bound_improves_on_grid():
    low, high = game.interval(6, 8, 28)
    assert grid.grid_ratio(6, 8, 128) == Q(805, 128) < low
    assert 6.29542 < low < high < 6.29543
    left, right = game.interval(6, 8, 12)
    assert left <= low < high <= right
    assert game.interval(6, 4) == (4, 4)


@pytest.mark.parametrize("k,w,r", [(True, 3, Q(2)), (0, 1, Q(2)), (2, 0, Q(1)),
                                    (2, 17, Q(1)), (2, 1, Q(1, 2)), (2, 5, 1.)])
def test_invalid_inputs(k, w, r):
    with pytest.raises(ValueError):
        game.curves(k, w, r)
    with pytest.raises(ValueError):
        game.interval(1, 2, 0)

