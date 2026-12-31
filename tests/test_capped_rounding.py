from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from luckyroute import capped_rounding as capped, mass_rounding as mass


def test_extremes_and_fractional_caps():
    assert capped.solve(1, 1).factor == 1
    assert capped.solve(2, 2).factor == F(3, 2)
    assert capped.solve(8, 2).factor == F(255, 128)
    assert float(capped.solve(8, 4).factor) == pytest.approx(1.58003363)
    assert capped.solve(8, 8).factor > mass.ratio(8)
    assert capped.solve(8, 20).factor == mass.ratio(8)
    for w in (2, 3, 4, 8, 12):
        low = mass.deterministic_ratio(w)
        with pytest.raises(ValueError):
            capped.solve(w, low-F(1, 1 << 30))
        factors = [capped.solve(w, b).factor for b in (low, 2, F(5, 2), 3, 4, 8, 256)]
        assert low >= factors[0] and factors[-1] == mass.ratio(w)
        assert factors == sorted(factors, reverse=True)


@pytest.mark.parametrize("w,b", [(True, 2), (0, 3), (2, 1), (3, 1.9), (3, False), (65, 2)])
def test_input_validation(w, b):
    with pytest.raises(ValueError):
        capped.solve(w, b)


def test_advice_and_threshold_crossings_are_causal():
    game = capped.solve(8, 4)
    s = game.start()
    assert game.step(s, F(1, 5)).buy_if_unpaid == 0
    d = game.step(s, F(1, 4))
    later = game.step(s, F(1, 4), buy=False)
    assert d.lower == later.lower < later.upper == d.upper
    assert 0 < d.buy_if_unpaid <= 1 and later.buy_if_unpaid < d.buy_if_unpaid
    assert game.step(d.after, 0).after.survival == d.lower
    with pytest.raises(ValueError):
        game.step(s, F(-1, 3))
    with pytest.raises(ValueError):
        game.step(s._replace(left=0), 1)
    with pytest.raises(ValueError):
        game.step(s._replace(survival=F(7, 6)), 1)


def test_delaying_after_offline_cost_saturates_requires_next_purchase_budget():
    for b, survival in ((2, F(0)), (3, F(2, 15))):
        g = capped.solve(3, b)
        a = g.step(g.start(), F(3, 5), buy=False).after
        d = g.step(a, F(9, 20), buy=False)
        assert d.after.offered == F(21, 20)
        assert d.upper == d.after.survival == survival
        assert g.step(d.after, 1).after.expected <= g.factor


@pytest.mark.parametrize("w,b", [(3, F(37, 20)), (4, F(193, 100)), (4, 2), (4, F(11, 4)), (4, 10)])
def test_every_action_prefix_with_changing_offers(w, b):
    # All policy endpoints and adaptive offers around legal thresholds.
    game = capped.solve(w, b)
    prefixes = {(game.start(), F(0))}
    for _ in range(w):
        descendants = set()
        for state, already_paid in prefixes:
            s, q = state.offered, state.survival
            threshold = (1+s)/game.cap - s
            limit = game.limits[state.left-1]-s
            offers = {0, F(1, 7), F(4, 7), 1, 3, threshold, limit,
                      threshold-F(1, 1000), limit-F(1, 1000)}
            for c, buy in product(offers, (False, True)):
                if c < 0:
                    continue
                d = game.step(state, c, buy=buy)
                a = d.after
                opt = min(1, s+c)
                assert 0 <= d.lower <= a.survival <= d.upper <= q
                assert q*(1-d.buy_if_unpaid) == a.survival
                if a.survival < q:
                    assert c > 0 and 1+s <= b*opt
                if a.survival:
                    assert s+c <= b*opt
                paid = already_paid + (q-a.survival)*(1+s)
                assert paid + a.survival*(s+c) == a.expected <= game.factor*opt
                if a.survival:
                    descendants.add((a, paid))
        prefixes = descendants


def _offline_lp(path, b):
    """One probability mass per purchase date. No continuation inequalities.

    A terminal string and every early stopping prefix share the same
    decisions. Forbid each action directly from its realized full cost.
    """
    scipy = pytest.importorskip("scipy.optimize")
    w = len(path)
    rows, rhs, bounds = [], [], []
    s, purchased = F(0), []
    for t, c in enumerate(path):
        purchased.append(s+1)
        s += c
        opt = min(s, 1)
        bounds.append((0, 1 if c > 0 and purchased[t] <= b*opt else 0))
        # Prefix expectation = s + sum_i p_i * (1+s_{i-1}-s).
        rows.append([float(v-s) for v in purchased] + [0.]*(w-t-1) + [-float(opt)])
        rhs.append(-float(s))
        if s > b*opt:
            rows.append([-1.]*(t+1)+[0.]*(w-t))
            rhs.append(-1.)
    rows.append([1.]*w + [0.])
    rhs.append(1.)
    result = scipy.linprog(np.r_[np.zeros(w), 1.], A_ub=rows, b_ub=rhs,
                           bounds=bounds+[(1, None)], method="highs")
    assert result.success
    return result.fun


@pytest.mark.parametrize("w,b", [(2, F(5, 3)), (4, F(193, 100)), (8, 2), (8, 3), (8, 4),
                                  (8, 8), (8, 32), (16, 3), (16, 5)])
def test_independent_stopping_lp_matches_exact_frontier(w, b):
    b = F(b)
    bounds = []
    # No use of the formula to pick a witness. Search the split.
    for j in range(w):
        early = [(1-F(1, 10**7))/b**i for i in range(1, j+1)]
        c = (1-sum(early))/(w-j)
        bounds.append(_offline_lp(early + [c]*(w-1-j) + [1], b))
    assert max(bounds) == pytest.approx(float(capped.solve(w, b).factor), abs=3.e-7)



def unreduced_game_tests(b, limits, s, n):
    """Independent expansion of every split, including both interior indices."""
    for j in range(n):
        forced = s
        for _ in range(j):
            forced = max(forced, (1+forced)/b)
        for m in range(1, n-j+1):
            h = n-j-m
            yield (j, m, h), forced, (1-(limits[h]-forced)/m)**m


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 12, 16, 23, 32])
def test_closed_form_and_search_against_all_rational_splits(n):
    for b in (2-F(1, 2**n), F(2), F(201, 100), F(8, 3), F(3), F(7), F(27), F(500)):
        g = capped.solve(n, b)
        deficit, witness = max((f/(1+x), indices) for indices, x, f
                               in unreduced_game_tests(b, g.limits, F(0), n))
        assert g.factor == 1/(1-deficit)
        assert g.witness == witness


@pytest.mark.parametrize("n", [2, 3, 4, 6, 8, 12])
def test_reduced_continuation_inequalities_preserve_the_minimum_slack(n):
    for b in (mass.deterministic_ratio(n), 2-F(1, 2**n), F(2), F(9, 4), F(5)):
        g = capped.solve(n, b)
        for s in (F(0), g.limits[n]/2, g.limits[n]):
            reduced = list(capped._tests(b, g.limits, s, n))
            full = list(unreduced_game_tests(b, g.limits, s, n))
            assert len(reduced) <= 2*n-1
            for q in (F(0), F(1, 4), F(3, 4), F(1)):
                def min_slack(rows):
                    return min(g.factor*(1+x-f)-q*(x-s) for _, x, f in rows)
                assert min_slack(reduced) == min_slack(full)
