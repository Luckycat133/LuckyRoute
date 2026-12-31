from fractions import Fraction as F

import numpy as np
import pytest

from luckyroute import capped_rounding as exact, mass_rounding as mass
from scripts import replay_capped as replay


@pytest.mark.parametrize("cap", [2, 3, 4, 8, 20])
def test_packed_replay_matches_scalar_exact_path_for_sparse_offers(cap):
    rng = np.random.default_rng(47)
    w, experts = 8, 6
    raw = rng.integers(0, 70, size=(35, w, 3))
    ids = np.argsort(rng.random((35, w, experts)), axis=-1)[..., :3]
    tips = rng.random(raw.shape) < .5
    game = exact.solve(w, cap)
    result = replay.probabilities(raw/128., ids, experts, game, tips)
    paid = 0.
    for i in range(len(ids)):
        for e in range(experts):
            state = game.start()
            for t in range(w):
                labels = np.flatnonzero(ids[i, t] == e)
                if not labels.size:
                    state = game.step(state, 0).after
                    continue
                ix = i, t, labels.item()
                d = game.step(state, F(int(raw[ix]), 128), buy=bool(tips[ix]))
                assert float(d.after.survival) == pytest.approx(result.after[ix], abs=1.e-10)
                assert float(state.survival) == pytest.approx(result.before[ix], abs=1.e-10)
                state = d.after
            paid += float(1-state.survival)
    audit = replay.audit(raw/128., ids, experts, result, float(game.factor), cap)
    assert audit["expected_loads"] == pytest.approx(paid)
    assert audit["expected_exceedances"][cap] == 0


def test_expected_violation_counts_paths_once():
    c = np.array([.125, 1., 2., 2., 2.])[None, :, None]
    ids = np.zeros(c.shape, dtype=int)
    # The first .25 purchases exceed 4 on that prefix. Of the .75
    # remaining, .25 never buy, so their repeated violations count once.
    after = np.array([.75, .75, .75, .5, .25])[None, :, None]
    before = np.concatenate([[[[1.]]], after[:, :-1]], axis=1)
    plan = mass.Purchases(before, after, 1-after/before)
    results = replay.audit(c, ids, 1, plan, 10)
    assert results["worst_realized"] == 8
    assert results["expected_exceedances"][4] == 1.
    assert results["expected_exceedances"][8] == 0
    with pytest.raises(ArithmeticError):
        replay.audit(c, ids, 1, plan, 10, 4)
    with pytest.raises(ArithmeticError):
        replay.audit(c, ids, 1, plan, 1)


def test_inactive_cap_preserves_projection_even_past_saturation():
    # All positive offers are at least 1/8. Every possible buying prefix
    # costs at most eight times its own optimum on this grid.
    rng = np.random.default_rng(405)
    raw = rng.integers(0, 10, (50, 8, 4))/8
    ids = np.broadcast_to(np.arange(4), raw.shape)
    tips = rng.random(raw.shape) < .45
    expected = mass.survival(raw, 1., 8, mode="project", advice=tips)
    actual = replay.probabilities(raw, ids, 4, exact.solve(8, 20), tips)
    np.testing.assert_allclose(actual.after, expected, atol=1.e-12)


def test_zero_cost_absent_and_malformed():
    g = exact.solve(3, 3)
    ids = np.zeros((1, 3, 1), int)
    plan = replay.probabilities(ids, ids, 1, g, ids > 0)
    assert not plan.conditional.any()
    assert replay.audit(ids, ids, 1, plan, float(g.factor), 3)["ratio"] is None
    with pytest.raises(ValueError):
        replay.probabilities(ids, ids, 1, g, ids)
    with pytest.raises(ValueError):
        replay.probabilities(ids, ids+1, 1, g, ids > 0)

