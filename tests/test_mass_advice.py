import numpy as np
import pytest

from luckyroute.mass_advice import features, fit, recommend


def test_bellman_one_expert_hand_computed():
    ids = np.array([[[0], [0]]], dtype=np.int64)
    offers = np.array([[[2.0], [1.0]]], dtype=np.float64)
    credits = fit(ids, offers, 1, 2.0, shrink=1)
    # t=1: future=0, count=1, total=0 -> est=0, ask=1.0>=2.0*(1-0) False -> future=0.5
    # Only one suffix, so shrinkage at each level keeps the same mean.
    assert credits.shape == (2 * 3 * 1 * 4,)
    assert np.all(credits >= 0.0) and np.all(credits <= 1.0)
    np.testing.assert_array_equal(credits[:12], .5)
    np.testing.assert_array_equal(credits[12:], 0.)


def test_no_future_leakage_in_features():
    ids = np.array([[[0, 1], [1, 2]]], dtype=np.int64)
    offers_a = np.array([[[0.5, 0.2], [0.1, 0.9]]], dtype=np.float64)
    offers_b = np.array([[[0.5, 0.2], [5.0, 9.0]]], dtype=np.float64)
    fa = features(ids, offers_a, 4, 1.0)
    fb = features(ids, offers_b, 4, 1.0)
    assert np.array_equal(fa[:, 0], fb[:, 0])


@pytest.mark.parametrize("bad_experts", [0, -1, 65537, True])
def test_reject_malformed_experts(bad_experts):
    ids = np.zeros((1, 1, 1), dtype=np.int64)
    offers = np.ones((1, 1, 1), dtype=np.float64)
    with pytest.raises(ValueError):
        features(ids, offers, bad_experts, 1.0)


@pytest.mark.parametrize("bad_price", [0.0, -1.0, float("inf"), float("nan"), True])
def test_reject_malformed_price_and_shrink(bad_price):
    ids = np.zeros((1, 1, 1), dtype=np.int64)
    offers = np.ones((1, 1, 1), dtype=np.float64)
    with pytest.raises(ValueError):
        features(ids, offers, 2, bad_price)
    with pytest.raises(ValueError):
        fit(ids, offers, 2, 1.0, shrink=0)


def test_zero_offers_skip_detection_and_recommend_boundary():
    offers = np.array([[0.0, 1.0, 2.0]], dtype=np.float64)
    credit = np.array([[1.0, 0.5, 0.0]], dtype=np.float32)
    rec = recommend(offers, credit, 2.0)
    np.testing.assert_array_equal(rec, [[False, True, True]])
    with pytest.raises(ValueError):
        recommend(offers, credit, -0.1)
    with pytest.raises(ValueError):
        recommend(offers, np.array([[1.2, 0.5, 0.0]]), 2.0)


def test_unconditional_suffix_values_roll_back_later_purchases():
    ids = np.zeros((1, 3, 1), dtype=int)
    # The last two offers together warrant a purchase on row 2, changing
    # the cost *seen at row 1* from 1.5 to the price.
    offers = np.array([[[0.01], [.75], [.75]]])
    code = features(ids, offers, 1, 1.)
    table = fit(ids, offers, 1, 1.)
    np.testing.assert_allclose(table[code].ravel(), [1., .75, 0.])
    other = offers.copy()
    other[0, 0, 0] = 10.
    np.testing.assert_array_equal(fit(ids, other, 1, 1.)[12:], table[12:])
    ids[0, 2, 0] = 1
    # A different future ID has no value for the returning expert.
    np.testing.assert_allclose(fit(ids, offers, 2, 1.)[features(ids, offers, 2, 1.)].ravel(),
                               [.75, 0., 0.])
