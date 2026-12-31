"""Independent small integer checks for prefix-eligible online covering."""
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute.online_cover import _constraints, cover_block, parameters


def _works(z, floor, k, available):
    return len(available) >= k and sum(sorted((z[i] for i in available), reverse=True)[:k]) >= floor


def _offline(keys, first, hot):
    """One common purchase set, intersected with the proposals seen so far."""
    cold = np.flatnonzero(~hot).tolist()
    for size in range(len(cold)+1):
        for subset in combinations(cold, size):
            visible = set(np.flatnonzero(hot))
            for z, ids in zip(keys, first):
                visible.update(set(ids).intersection(subset))
                if not _works(z, sum(z[ids]), len(ids), visible):
                    break
            else:
                return size
    raise AssertionError("proposal must be feasible")


def test_capped_residuals_match_all_feasible_sets_even_for_negative_scores():
    for z in product([-3, -1, 2], repeat=4):
        for k in (1, 2, 3):
            for fixed in range(5):
                certain, optional = list(range(fixed)), list(range(fixed, 4))
                for floor in {sum(v) for v in combinations(z, k)}:
                    tests = list(_constraints(z, certain, optional, k, floor))
                    for selected in product([0, 1], repeat=len(optional)):
                        actual = certain+[i for i, on in zip(optional, selected) if on]
                        passes = all(sum(x*a for x, a in zip(selected, coeff)) >= r for r, coeff in tests)
                        assert passes == _works(z, floor, k, actual)


def test_offline_charging_and_feasibility():
    rng = np.random.default_rng(125)
    for b, k in product((1, 3, 5), (1, 2, 4)):
        for _ in range(24):
            keys = rng.integers(-9, 9, (b, 7))
            first = np.stack([rng.permutation(7)[:k] for _ in range(b)])
            hot = rng.random(7) < .3
            result = cover_block(keys, first, hot)
            opt = _offline(keys, first, hot)
            seen, used = set(np.flatnonzero(hot)), set()
            for z, p, ids in zip(keys, first, result.choices):
                seen.update(p)
                assert len(set(ids)) == k and set(ids) <= seen and z[ids].sum() >= z[p].sum()
                used.update(i for i in ids if not hot[i])
            assert len(used) == result.cost >= opt
            assert all(0 <= w < 2*result.scale for w in result.weights)
            assert {i for i, w in enumerate(result.weights) if w} == {i for i in seen if not hot[i]}
            assert result.updates <= opt*result.scale.bit_length()
            assert sum(result.weights) <= result.scale*(1+(result.multiplier+1)*result.updates)
            if opt == 0:
                assert result.cost == result.fallbacks == 0


def test_marks_reused_and_rounding_can_fail_without_changing_weights():
    # Offer each cold ID with an equal resident first. Then require any cold.
    # A large enough pool makes the fractional constraint pass before saturation.
    n = 128
    keys = np.zeros((n+2, n+1))
    keys[-2:, 1:] = 1
    first = np.array([*range(1, n+1), n, n])[:, None]
    hot = np.arange(n+1) == 0
    scale, _ = parameters(n+2, 1)
    lo, hi = (cover_block(keys, first, hot, tickets=[v]*(n+1)) for v in (1, scale))
    assert lo.weights == hi.weights and lo.updates == hi.updates
    assert lo.cost == hi.cost == 1
    assert lo.fallbacks == 0 and hi.fallbacks == 1
    assert lo.choices[-2:].ravel().tolist() == [1, 1]
    assert hi.choices[-2:].ravel().tolist() == [n, n]
    keys[-1, 1:] = -1
    first[-1] = 1
    other = cover_block(keys, first, hot, tickets=[scale]*(n+1))
    np.testing.assert_array_equal(hi.choices[:-1], other.choices[:-1])


def test_exact_binary_score_and_ineligible_future():
    # Ordinary binary64 addition loses the +1, so a rounded comparison could
    # substitute resident 2 on the first row. Expert 3 is still ineligible.
    keys = [[2.**90, 1., 0., 2.], [0., 1., 0., 2.]]
    out = cover_block(keys, [[0, 1], [0, 3]], [True, False, True, False])
    assert out.choices.tolist() == [[0, 1], [3, 1]]
    assert not out.choices.flags.writeable


@pytest.mark.parametrize("tickets", [[0, 1], [2, 1], [1., 1.], [[1, 1]], [True, False]])
def test_validate_ticket_support(tickets):
    with pytest.raises(ValueError):
        cover_block([[1, 2]], [[0]], [True, False], tickets=tickets)


@pytest.mark.parametrize("b,k", [(0, 1), (1, -1), (True, 2), (2, 1.)])
def test_invalid_parameters(b, k):
    with pytest.raises(ValueError):
        parameters(b, k)



@pytest.mark.parametrize("k", [2, 6])
def test_strict_uniform_penalty_nested_minimax(k):
    from fractions import Fraction
    from itertools import permutations

    from luckyroute.online_cover import survivor_block
    from scripts.audit_online_cover import encode

    n = 5
    keys, first, hot = encode(np.triu(np.ones((n, n), bool)), k)
    seen = []
    for permutation in permutations(range(k+2, k+2+n)):
        order = list(permutation)+list(range(k+2))
        out = survivor_block(keys, first, hot, priority=order)
        assert out.switch is None and out.first_pool == tuple(range(k+2, k+2+n))
        assert all(set(ids) & set(range(k+2+i, k+2+n)) for i, ids in enumerate(out.choices[1+n:]))
        seen.append(out.cost)
    assert min(seen) == 3 and max(seen) == n+2
    assert Fraction(sum(seen), len(seen)) == 2+sum(Fraction(1, i) for i in range(1, n+1))


@pytest.mark.parametrize("fallback", ["minimum", "cover"])
def test_intersection_exhaustion_and_permanent_switch(fallback):
    from luckyroute.online_cover import survivor_block
    from scripts.audit_online_cover import encode

    demands = [[True, True, False, False], [False, False, True, True], [True]*4]
    z, first, hot = encode(demands, k=2)
    trial = survivor_block(z, first, hot, fallback=fallback, seed=8)
    assert trial.switch == 6 and trial.first_pool == (4, 5)
    assert trial.cost == 4
    # Changing the final row's scores and eligibility cannot alter the prefix.
    z[-1] = 0
    first[-1] = [0, 1]
    alternate = survivor_block(z, first, hot, fallback=fallback, seed=8)
    np.testing.assert_array_equal(trial.choices[:-1], alternate.choices[:-1])


def test_minimum_fallback_is_row_cost_optimal_brute_force():
    from luckyroute.online_cover import survivor_block

    rng = np.random.default_rng(922)
    for _ in range(80):
        z = rng.integers(-5, 6, (8, 8))
        first = np.stack([rng.permutation(8)[:3] for _ in range(8)])
        hot = rng.random(8) < .25
        out = survivor_block(z, first, hot)
        paid = set(np.flatnonzero(hot))
        visible = set(paid)
        for row, p, selected in zip(z, first, out.choices):
            visible.update(p)
            best = min(len(set(c)-paid) for c in combinations(visible, 3)
                       if sum(row[i] for i in c) >= sum(row[p]))
            assert set(selected) <= visible and sum(row[selected]) >= sum(row[p])
            assert len(set(selected)-paid) == best
            paid.update(selected)


@pytest.mark.parametrize("kwargs", [
    dict(priority=[0]), dict(priority=[0, 0]), dict(priority=[1., 0.]),
    dict(priority=[1, 2]), dict(fallback="unknown")])
def test_bad_priority_or_fallback(kwargs):
    from luckyroute.online_cover import survivor_block
    with pytest.raises(ValueError):
        survivor_block([[1, 2]], [[0]], [True, False], **kwargs)

