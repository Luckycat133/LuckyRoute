"""Finite-grid allocation tests. No model files or accelerator required."""
import itertools

import numpy as np
import pytest

from luckyroute.joint_allocator import solve_generic_joint_allocation, solve_model_joint_profiles


def solve(rows, budget, *, priorities=None, bounds=(0, 500), weights=None):
    return solve_generic_joint_allocation(
        rows, budget, 0.75, priorities or [1.0] * len(rows), bounds, weights,
    )


def test_shadow_price_jump_keeps_penalties_paired():
    # Both layers jump at the same price. Priority resolves the tie without
    # making up a capacity or keeping the delta from a different capacity.
    table = [(1, 0.4, 0.2, 0.1), (3, 0.0, 0.0, 0.0)]
    assert solve([table, table], 4, priorities=[1, 2]) == ([1, 3], [0.4, 0.0])
    with pytest.raises(ValueError, match="no feasible"):
        solve([table, table], 3)


def test_nonconvex_grid_and_infeasible_hole():
    rows = [[(1, 0.8, 0, 0.3), (2, 0.2, 0, 0.29), (4, 0.0, 0, 0)]]
    assert solve(rows, 2) == ([2], [0.2])
    with pytest.raises(ValueError, match="no feasible"):
        solve(rows, 3)  # inside the range, gcd=1, still unreachable
    with pytest.raises(ValueError, match="no feasible"):
        solve(rows, 4, bounds=(1, 3))
    with pytest.raises(ValueError, match="no admissible"):
        solve(rows, 0, bounds=(0, 0))


def test_duplicate_capacity_ties_and_sparse_large_grid():
    rows = [[(1, 0.6, 0.2, 0.2), (1, 0.4, 0.2, 0.2), (1, 0.8, 0.6, 0.9)]]
    assert solve(rows, 1) == ([1], [0.4])
    huge = [[(0, 1, 0, 2), (10**9, 0, 0, 1)], [(2, 0, 0.1, 0), (3, 0, 0.1, 0)]]
    assert solve(huge, 10**9 + 3, bounds=(0, 10**9)) == ([10**9, 3], [0, 0])


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_bad_costs_rejected(bad):
    with pytest.raises(ValueError):
        solve([[(2, 0, bad, 0)]], 2)
    with pytest.raises(ValueError):
        solve([[(2, 0, 0, 0)]], 2, weights=[bad])


def test_all_budgets_against_exhaustive_search():
    rng = np.random.default_rng(151)
    for _ in range(25):
        tables = [
            [(int(rng.integers(1, 8)), d / 10, rng.random(), rng.random()) for d in range(5)]
            for _ in range(4)
        ]
        weights = rng.random(4)
        def cost(rows):
            return sum(r[3] + 0.75 * w * r[2] for r, w in zip(rows, weights))
        best = {}
        for rows in itertools.product(*tables):
            s = sum(row[0] for row in rows)
            best[s] = min(cost(rows), best.get(s, np.inf))
        for budget in range(4, 29):
            if budget not in best:
                with pytest.raises(ValueError, match="no feasible"):
                    solve(tables, budget, weights=weights)
                continue
            caps, deltas = solve(tables, budget, weights=weights)
            assert sum(caps) == budget
            chosen = [next(r for r in tab if r[:2] == (c, d))
                      for tab, c, d in zip(tables, caps, deltas)]
            assert cost(chosen) == pytest.approx(best[budget], abs=1e-12)


def test_fixed_capacity_and_sublinear_proxy():
    score = np.array([[0.7, 0.5, 0.1], [0.1, 0.6, 0.9]])
    doc = solve_model_joint_profiles([0.1], [score], [np.arange(3)], 3, 2, 1.0, gamma=0.36)
    for profile in doc["profiles"].values():
        assert profile["caps"] == [3]
        assert profile["stats"]["avg_miss_rate"] == 0


def test_pair_grid_matches_direct_stable_topk_even_with_ties():
    from luckyroute.joint_allocator import _eval_from_top_pair, _pair_grid, eval_layer_point

    rng = np.random.default_rng(183)
    for k in (1, 2, 4, 8):
        eff = rng.integers(-8, 12, (35, 8)).astype(np.float32) / 4
        exact = np.argsort(-eff, axis=-1, kind="stable")[:, :k]
        order = rng.permutation(8)
        grid = _pair_grid(eff, order, range(9), k)
        for cap, (hot, cold, base) in grid.items():
            for delta in (0., .25, .5, 2.):
                for scale in (0., .5, 1., 1.5):
                    actual = _eval_from_top_pair(hot, cold, delta, scale, base)
                    expected = eval_layer_point(eff, exact, order, cap, delta, scale, k)
                    assert actual == pytest.approx(expected)


def test_clamped_exponent_refits_intercept_and_reports_its_own_r2():
    from luckyroute.joint_allocator import fit_empirical_kl_exponent

    x = np.array([.02, .04, .08])
    y = 42. * x**5
    fit = fit_empirical_kl_exponent(subs=x, kls=y, clamp=(1.0, 3.0))
    assert fit["gamma"] == 3.0
    assert fit["a"] == pytest.approx(np.exp(np.mean(np.log(y) - 3 * np.log(x))))
    pred = fit["a"] * x**3
    assert fit["r2"] == pytest.approx(1 - ((pred-y)**2).sum()/((y-y.mean())**2).sum(), abs=1e-6)
    for kwargs in (dict(subs=x), dict(subs=x, kls=y[:2]), dict(clamp=(3., 1.))):
        with pytest.raises(ValueError):
            fit_empirical_kl_exponent(**kwargs)
