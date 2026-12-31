"""Standalone NumPy pytest suite for luckyroute.staging_score."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute import staging_score as ss


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _design_cols(X: np.ndarray) -> np.ndarray:
    cols = np.column_stack([X[:, i] + ss.GROUP_OFFSETS[i] for i in range(ss.N_FEATURES)])
    return np.column_stack([cols, np.full(X.shape[0], ss.N_PARAMS - 1, dtype=np.int64)])


def test_public_api_and_constants() -> None:
    assert ss.GROUP_WIDTHS == (42, 39, 5, 8, 8)
    assert ss.GROUP_OFFSETS == (0, 42, 81, 86, 94)
    assert ss.N_FEATURES == 5 and ss.N_PARAMS == 103 and ss.L2_PENALTY == 4.0
    for name in ss.__all__:
        assert hasattr(ss, name)


def test_features_caps_ties_gaps_padding_and_holdout() -> None:
    rng = np.random.default_rng(7)
    s_dim, t_dim, e_dim = 2, 2, 10
    votes = np.zeros((s_dim, t_dim, 39, e_dim), dtype=np.int8)
    gaps = np.full((s_dim, t_dim, 39, e_dim), -20, dtype=np.int8)
    avail = np.zeros_like(votes, dtype=bool)
    # Block (0, 0, 1): 7 offers -> count cap 7, rank cap 4, ties on (-gaps, -votes, eid)
    for eid, (v, g) in enumerate([(8, -5), (8, -5), (8, -12), (5, 10), (3, -1), (2, -2), (1, -3)]):
        votes[0, 0, 1, eid], gaps[0, 0, 1, eid], avail[0, 0, 1, eid] = v, g, True
    # Block (1, 1, 37): >8 offers -> count cap 7, negative int8 gap
    votes[1, 1, 37, :9], gaps[1, 1, 37, :9], avail[1, 1, 37, :9] = 2, -120, True
    init = rng.random((39, e_dim)) < 0.3
    recent = rng.random(votes.shape) < 0.3
    prev = rng.random(votes.shape) < 0.3
    feats = ss.features(votes, gaps, init, recent, prev, avail)
    assert feats.dtype == np.int32 and feats.shape == (16, 5)
    assert feats[:, 2].max() == 4 and feats[:, 3].max() == 7
    assert set(np.unique(feats[:, 1])).issubset({1, 37})  # padded full 39-layer geometry
    # Rank by descending gap, then votes, then expert ID. The fifth and later ranks share a bucket.
    order_block0 = np.lexsort((
        np.arange(7, dtype=np.int64),
        -np.array([8, 8, 8, 5, 3, 2, 1], dtype=np.int64),
        -np.array([-5, -5, -12, 10, -1, -2, -3], dtype=np.int64),
    ))
    ranks_block0 = np.empty(7, dtype=np.int32)
    ranks_block0[order_block0] = np.minimum(np.arange(7, dtype=np.int32), 4)
    assert np.array_equal(feats[:7, 2], ranks_block0)
    # Holdout mutation leaves other span's features unchanged
    votes_mut, avail_mut = votes.copy(), avail.copy()
    votes_mut[1, 0, 5, 0], avail_mut[1, 0, 5, 0] = 4, True
    feats_mut = ss.features(votes_mut, gaps, init, recent, prev, avail_mut)
    original = np.isin(np.flatnonzero(avail_mut), np.flatnonzero(avail))
    assert np.array_equal(feats, feats_mut[original])
    np.testing.assert_array_equal(feats[7:, 2], [0, 1, 2, 3, 4, 4, 4, 4, 4])


def test_fit_gradient_objective_and_predict_reference() -> None:
    rng = np.random.default_rng(42)
    n = 240
    X = np.column_stack([rng.integers(0, w, size=n) for w in ss.GROUP_WIDTHS]).astype(np.int32)
    y = rng.integers(0, 2, size=n).astype(np.int32)
    w = ss.fit(X, y, l2_penalty=ss.L2_PENALTY)
    assert w.dtype == np.float32 and w.shape == (ss.N_PARAMS,)
    # Dense independent design matrix for gradient & objective check
    cols = _design_cols(X)
    D = np.zeros((n, ss.N_PARAMS), dtype=np.float64)
    D[np.arange(n)[:, None], cols] = 1.0
    theta = w.astype(np.float64)
    pen = np.full(ss.N_PARAMS, ss.L2_PENALTY, dtype=np.float64)
    pen[-1] = 0.0  # unpenalized last intercept
    eta = D @ theta
    grad = D.T @ (_sigmoid(eta) - y) + pen * theta
    obj = float((np.logaddexp(0.0, eta) - y * eta).sum() + 0.5 * np.dot(pen * theta, theta))
    assert np.isfinite(obj) and np.max(np.abs(grad)) / n < 2e-7
    # Direct predict reference with same coefficients
    pred = ss.predict(X, w)
    ref = _sigmoid(eta).astype(np.float32)
    assert pred.dtype == np.float32 and np.allclose(pred, ref, atol=1e-6, rtol=1e-5)
    # Residuals & closed-form constant design mean with mixed labels
    resid = y.astype(np.float64) - _sigmoid(eta)
    assert resid.shape == (n,) and np.all(np.isfinite(resid))
    X_const = np.zeros((6, ss.N_FEATURES), dtype=np.int32)
    y_const = np.array([0, 0, 1, 1, 1, 1], dtype=np.int32)
    w_const = ss.fit(X_const, y_const, l2_penalty=ss.L2_PENALTY)
    p_mean = y_const.mean()
    expected_intercept = np.log(p_mean / (1.0 - p_mean))
    assert np.allclose(w_const[:-1], 0.0, atol=1e-6)
    assert np.isclose(w_const[-1], expected_intercept, atol=1e-6)
    # Bool labels match integer labels
    w_bool = ss.fit(X, y.astype(bool), l2_penalty=ss.L2_PENALTY)
    assert np.array_equal(w_bool, w)


def test_constants_edge_cases_and_invalid_inputs() -> None:
    X = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=np.int32)
    with pytest.raises(ValueError):
        ss.fit(X, np.zeros(2, dtype=np.int32))
    with pytest.raises(ValueError):
        ss.fit(X, np.ones(2, dtype=np.int32))
    empty_pred = ss.predict(np.empty((0, 5), dtype=np.int32), np.zeros(ss.N_PARAMS, dtype=np.float32))
    assert empty_pred.dtype == np.float32 and empty_pred.shape == (0,)
    # Invalid inputs: signed negative & uint64 overflow
    with pytest.raises(ValueError):
        ss.predict(np.array([[-1, 0, 0, 0, 0]], dtype=np.int64), np.zeros(ss.N_PARAMS, dtype=np.float32))
    with pytest.raises(ValueError):
        ss.predict(np.array([[np.iinfo(np.uint64).max, 0, 0, 0, 0]], dtype=np.uint64), np.zeros(ss.N_PARAMS, dtype=np.float32))
    with pytest.raises(ValueError):
        ss.fit(np.array([[np.iinfo(np.uint64).max, 0, 0, 0, 0]], dtype=np.uint64), np.array([0], dtype=np.int32))
    votes = np.zeros((1, 1, 39, 2), dtype=np.uint64)
    votes[0, 0, 0, 0] = np.iinfo(np.uint64).max
    gaps = np.zeros((1, 1, 39, 2), dtype=np.int8)
    mask = np.zeros((39, 2), dtype=bool)
    avail = np.zeros((1, 1, 39, 2), dtype=bool)
    with pytest.raises(ValueError):
        ss.features(votes, gaps, mask, avail, avail, avail)
    # Invalid y dimensions, nonfinite penalties/tols, invalid max_iter
    with pytest.raises(ValueError):
        ss.fit(X, np.array([[0, 1]], dtype=np.int32))
    for bad_pen in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            ss.fit(X, np.array([0, 1], dtype=np.int32), l2_penalty=bad_pen)
    for bad_tol in (0.0, -1e-5, np.inf, np.nan):
        with pytest.raises(ValueError):
            ss.fit(X, np.array([0, 1], dtype=np.int32), tol=bad_tol)
    for bad_iter in (0, -3, False, True, 1.5):
        with pytest.raises(ValueError):
            ss.fit(X, np.array([0, 1], dtype=np.int32), max_iter=bad_iter)  # type: ignore[arg-type]
    # Nonfinite weights & invalid votes
    for bad_w in (np.nan, np.inf, -np.inf):
        w_bad = np.full(ss.N_PARAMS, bad_w, dtype=np.float32)
        with pytest.raises(ValueError):
            ss.predict(X, w_bad)
    votes_bad = np.zeros((1, 1, 39, 2), dtype=np.int8)
    votes_bad[0, 0, 0, 0] = 9
    with pytest.raises(ValueError):
        ss.features(votes_bad, gaps, mask, avail, avail, avail)
    # Rank ties scalar reference check
    v_tie = np.zeros((1, 1, 39, 3), dtype=np.int8)
    g_tie = np.zeros((1, 1, 39, 3), dtype=np.int8)
    av_tie = np.zeros((1, 1, 39, 3), dtype=bool)
    v_tie[0, 0, 0, :] = 4
    g_tie[0, 0, 0, :] = -2
    av_tie[0, 0, 0, :] = True
    f_tie = ss.features(v_tie, g_tie, np.zeros((39, 3), dtype=bool), av_tie, av_tie, av_tie)
    assert list(f_tie[:, 2]) == [0, 1, 2]
