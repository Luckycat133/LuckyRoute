"""Unit tests for luckyroute.placement_transfer."""

import numpy as np
import pytest

from luckyroute.placement_transfer import rank_mask, transfer


def test_rank_mask_ties_and_caps() -> None:
    counts = np.array([[5.0, 5.0, 2.0, 5.0], [1.0, 9.0, 9.0, 0.0]])
    mask = rank_mask(counts, [2, 1])
    expected = np.array([[True, True, False, False], [False, True, False, False]])
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, expected)


def test_rank_mask_zero_and_full_caps() -> None:
    counts = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(rank_mask(counts, [0, 2]), np.array([[False, False], [True, True]]))


def test_transfer_stale_prior_and_tie_break_lower_w() -> None:
    source = np.array([[100, 0, 0, 0]])
    chunks = np.array([
        [[0, 9, 8, 1]],
        [[0, 8, 9, 1]],
        [[0, 9, 7, 2]],
    ])
    mask, best_w, costs = transfer(source, chunks, [2], weights=(1.0, 0.5, 0.0))
    assert best_w == 0.0
    assert set(costs.keys()) == {0.0, 0.5, 1.0}
    assert costs[0.0] <= costs[0.5] <= costs[1.0]
    np.testing.assert_array_equal(mask, np.array([[False, True, True, False]]))


def test_transfer_cv_no_future_leakage_and_refit() -> None:
    source = np.array([[10, 10, 10, 10]])
    c0 = np.array([[10, 0, 0, 0]])
    c1 = np.array([[0, 10, 0, 0]])
    future_leak = np.array([[0, 0, 1000, 1000]])
    chunks = np.stack([c0, c1, future_leak], axis=0)
    mask_obs, w_obs, costs_obs = transfer(source, chunks[:2], [2], weights=(0.0, 0.5, 1.0))
    mask_all, w_all, costs_all = transfer(source, chunks, [2], weights=(0.0, 0.5, 1.0))
    assert costs_obs[0.0] == 0
    assert w_obs == 0.0
    assert np.array_equal(mask_obs, np.array([[True, True, False, False]]))
    assert costs_all[0.0] > 0
    assert w_all != w_obs or not np.array_equal(mask_all, mask_obs)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        rank_mask(np.array([[-1.0, 2.0]]), [1])
    with pytest.raises(ValueError):
        rank_mask(np.array([[np.nan, 2.0]]), [1])
    with pytest.raises(ValueError):
        rank_mask(np.array([[1.0, 2.0]]), [3])
    source = np.array([[1, 1]])
    one_chunk = np.array([[[1, 1]], [[1, 1]]])[:1]
    with pytest.raises(ValueError):
        transfer(source, one_chunk, [1])
    with pytest.raises(ValueError):
        transfer(source, np.array([[[-1, 1]], [[1, 1]]]), [1])
    with pytest.raises(ValueError):
        transfer(source, np.array([[[1.5, 1]], [[1, 1]]]), [1])
    with pytest.raises(ValueError):
        transfer(np.array([[0, 0]]), np.array([[[1, 1]], [[1, 1]]]), [1])


def test_overflow_and_tied_validation_error():
    with pytest.raises(ValueError):
        transfer(np.array([[2**63]], dtype=np.uint64), np.ones((2, 1, 1), dtype=int), [1])
    with pytest.raises(ValueError):
        rank_mask(np.ones((2, 3)), [True, 1])
    mask, w, losses = transfer([[1, 2]], [[[3, 1]], [[1, 4]]], [2])
    assert mask.all() and w == 0. and set(losses.values()) == {0}
