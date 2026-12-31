"""Tests for luckyroute.cache_reference (Max Rank and Cache-Prior)."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute.cache_reference import cache_prior, max_rank


def _oracle_max_rank_row(keys_row: np.ndarray, resident: np.ndarray, k: int, m: int, j: int) -> np.ndarray:
    order = np.argsort(-keys_row, kind="stable")
    picked: list[int] = []
    seen: set[int] = set()

    for eid in order[:j]:
        eid_int = int(eid)
        if eid_int not in seen:
            picked.append(eid_int)
            seen.add(eid_int)

    for eid in order[:m]:
        eid_int = int(eid)
        if resident[eid_int] and eid_int not in seen and len(picked) < k:
            picked.append(eid_int)
            seen.add(eid_int)

    for eid in order:
        eid_int = int(eid)
        if eid_int not in seen and len(picked) < k:
            picked.append(eid_int)
            seen.add(eid_int)

    picked_arr = np.array(sorted(picked[:k]), dtype=np.int64)
    reorder = np.argsort(-keys_row[picked_arr], kind="stable")
    return picked_arr[reorder]


def _oracle_cache_prior_row(
    keys_row: np.ndarray, resident: np.ndarray, k: int, boost: float, j: int
) -> np.ndarray:
    order = np.argsort(-keys_row, kind="stable")
    top_j = set(int(eid) for eid in order[:j])
    adjusted = keys_row.copy()
    for eid in range(keys_row.shape[0]):
        if eid in top_j or resident[eid]:
            adjusted[eid] = adjusted[eid] + boost
    selected = np.sort(np.argsort(-adjusted, kind="stable")[:k])
    reorder = np.argsort(-keys_row[selected], kind="stable")
    return selected[reorder]


def test_max_rank_matches_oracle_and_descending_order():
    rng = np.random.default_rng(42)
    keys = rng.normal(size=(8, 12))
    resident = np.array([True, False, False, True, False, True, False, False, True, False, False, False])
    k, m, j = 4, 8, 1

    got = max_rank(keys, resident, k, m, j=j)
    expected = np.stack([_oracle_max_rank_row(keys[i], resident, k, m, j) for i in range(keys.shape[0])])
    np.testing.assert_array_equal(got, expected)

    for i in range(keys.shape[0]):
        row_keys = keys[i, got[i]]
        assert np.all(row_keys[:-1] >= row_keys[1:])


def test_max_rank_ties_and_promotions():
    keys = np.array([
        [5.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 5.0],
    ])
    resident = np.array([False, False, True, True, False, False])

    got = max_rank(keys, resident, k=3, m=5, j=1)
    expected = np.stack([_oracle_max_rank_row(keys[i], resident, 3, 5, 1) for i in range(2)])
    np.testing.assert_array_equal(got, expected)


def test_cache_prior_matches_oracle_and_preserves_native_order():
    rng = np.random.default_rng(7)
    keys = rng.normal(size=(6, 10))
    resident = np.array([False, True, False, False, True, False, False, True, False, False])
    k, boost, j = 4, 1.5, 1

    got = cache_prior(keys, resident, k, boost, j=j)
    expected = np.stack([_oracle_cache_prior_row(keys[i], resident, k, boost, j) for i in range(6)])
    np.testing.assert_array_equal(got, expected)

    for i in range(6):
        row_keys = keys[i, got[i]]
        assert np.all(row_keys[:-1] >= row_keys[1:])


def test_cache_prior_zero_boost_matches_top_k():
    keys = np.array([[0.1, 0.9, 0.5, 0.8, 0.2]])
    resident = np.array([True, False, True, False, False])
    got = cache_prior(keys, resident, k=3, boost=0.0, j=1)
    expected = np.array([[1, 3, 2]], dtype=np.int64)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"k": 5, "m": 4, "j": 1},
        {"k": 3, "m": 6, "j": 4},
        {"k": 3, "m": 4, "j": -1},
        {"k": 3, "m": 4, "j": True},
    ],
)
def test_validation_bounds(bad_kwargs):
    keys = np.ones((2, 5))
    resident = np.array([True, False, False, False, False])
    with pytest.raises(ValueError):
        max_rank(keys, resident, **bad_kwargs)


def test_validation_non_finite_and_mask_dtype():
    keys = np.array([[1.0, np.inf, 2.0, 3.0]])
    resident = np.array([True, False, False, False])
    with pytest.raises(ValueError):
        max_rank(keys, resident, k=2, m=3, j=1)

    finite_keys = np.array([[1.0, 2.0, 3.0, 4.0]])
    bad_resident = np.array([1, 0, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        max_rank(finite_keys, bad_resident, k=2, m=3, j=1)

    with pytest.raises(ValueError):
        cache_prior(finite_keys, resident, k=2, boost=-0.1, j=1)

    with pytest.raises(ValueError):
        cache_prior(finite_keys, resident, k=2, boost=np.nan, j=1)


def test_exact_tie_across_promoted_and_non_promoted_experts():
    keys = np.array([[5., 2., 2., 1.]])
    hot = np.array([False, False, True, False])
    np.testing.assert_array_equal(cache_prior(keys, hot, 3, 1., 0), [[0, 1, 2]])
    np.testing.assert_array_equal(max_rank(keys, hot, 3, 4, 1), [[0, 1, 2]])


def test_exact_cost_curves_against_uniform_and_ranked_sorts():
    from scripts.calibrate_cache_reference import cost_curves, STEPS
    from scripts.match_verification import _union
    rng = np.random.default_rng(361)
    for k in (1, 3, 4):
        z = rng.integers(-6, 9, (12, 9)).astype(np.float32)
        hot = rng.permutation(9) < 5
        scale = 5.25
        rc, pc = cost_curves(z, hot, k, 3, scale)
        for m in range(k, z.shape[1] + 1):
            assert rc[m] == _union(max_rank(z, hot, k, m), hot, 3)
        # Verify both neighbors of every change in the discrete curve.
        changes = np.flatnonzero(np.diff(pc))
        for i in np.unique(np.r_[changes, changes + 1, 0, STEPS]):
            assert pc[i] == _union(cache_prior(z, hot, k, int(i)/STEPS * scale), hot, 3)


def test_frozen_pilot_current_plan_consistency():
    from scripts import calibrate_cache_reference as cf, calibrate_paid
    from scripts.match_verification import read
    match = read()
    selected = cf.read()
    fitted = calibrate_paid.read()
    assert selected["target"] == match["mass_guard"]["union"] == fitted["target"]
    assert abs(selected["rank_cost"] - selected["target"]) < .02 * selected["target"]
    assert all(x > 0 and x < 10 for x in selected["layer_range"])
    assert fitted["tau"] <= match["mass_guard"]["tau"]
    assert selected["paid_cost"] < fitted["union"]
