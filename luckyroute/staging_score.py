"""Causal one-step staging scorer for MoE expert routing.

Training-only module for fitting and evaluating a ridge-regularized binomial
logistic additive model over candidate expert offers. Labels ``y`` are binary
0/1 demand indicators (whether an offered expert was actually needed on the
target step). Within each ``(s, t, l)`` block, offers are ranked by exact
tie-breaking order using ``lexsort`` over ``(-votes, -gaps, expert_id)`` so
ties remain deterministic.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from luckyroute.forecast_table import MARGINS, features as _forecast_features

GROUP_WIDTHS: Tuple[int, int, int, int, int] = (42, 39, 5, 8, 8)
GROUP_OFFSETS: Tuple[int, int, int, int, int] = (0, 42, 81, 86, 94)
N_FEATURES: int = 5
N_PARAMS: int = 103
L2_PENALTY: float = 4.0


def _check_int_array(arr: np.ndarray, name: str) -> None:
    if arr.dtype == np.bool_ or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be integer")


def features(
    votes: np.ndarray,
    gaps: np.ndarray,
    initial: np.ndarray,
    recent: np.ndarray,
    previous: np.ndarray,
    available: np.ndarray,
) -> np.ndarray:
    """Return integer feature matrix [#offers, 5] in row-major available order."""
    votes_arr = np.asarray(votes)
    gaps_arr = np.asarray(gaps)
    init_arr = np.asarray(initial)
    recent_arr = np.asarray(recent)
    prev_arr = np.asarray(previous)
    avail_arr = np.asarray(available)
    if init_arr.dtype != np.bool_:
        raise ValueError("initial must be bool")
    if recent_arr.dtype != np.bool_ or prev_arr.dtype != np.bool_:
        raise ValueError("recent and previous must be bool")
    if avail_arr.dtype != np.bool_:
        raise ValueError("available must be bool")
    if votes_arr.ndim != 4:
        raise ValueError("expected 4D [S, T, 39, E] inputs")
    s_dim, t_dim, l_sub, e_dim = votes_arr.shape
    if l_sub != 39:
        raise ValueError("expected 39 target layers")
    shape = (s_dim, t_dim, l_sub, e_dim)
    if gaps_arr.shape != shape or recent_arr.shape != shape or prev_arr.shape != shape or avail_arr.shape != shape:
        raise ValueError("incompatible 4D input shapes")
    if init_arr.shape != (l_sub, e_dim):
        raise ValueError("incompatible initial shape")
    _check_int_array(votes_arr, "votes")
    if gaps_arr.dtype != np.int8:
        raise ValueError("gaps must be int8")
    if votes_arr.dtype.kind == "u":
        invalid_votes = (votes_arr > 8).any()
    else:
        invalid_votes = (votes_arr < 0).any() or (votes_arr > 8).any()
    if invalid_votes:
        raise ValueError("votes must be in [0, 8]")
    if (avail_arr & (votes_arr <= 0)).any():
        raise ValueError("available must be a subset of positive votes")
    nz_s, nz_t, nz_l, nz_e = np.nonzero(avail_arr)
    n_offers = nz_s.shape[0]
    if n_offers == 0:
        return np.empty((0, N_FEATURES), dtype=np.int32)
    codes = _forecast_features(votes_arr, gaps_arr, init_arr, recent_arr, prev_arr)
    mv = (codes >> 3).astype(np.int32)[nz_s, nz_t, nz_l, nz_e]
    ctx = (codes & 0x7).astype(np.int32)[nz_s, nz_t, nz_l, nz_e]
    block_ids = np.ravel_multi_index((nz_s, nz_t, nz_l), (s_dim, t_dim, l_sub))
    gap_vals = gaps_arr[nz_s, nz_t, nz_l, nz_e].astype(np.int64, copy=False)
    vote_vals = votes_arr[nz_s, nz_t, nz_l, nz_e].astype(np.int64, copy=False)
    order = np.lexsort((nz_e.astype(np.int64, copy=False), -vote_vals, -gap_vals, block_ids))
    blocks_sorted = block_ids[order]
    _, starts, grp_sizes = np.unique(blocks_sorted, return_index=True, return_counts=True)
    grp_counts = np.minimum(grp_sizes - 1, 7).astype(np.int32)
    counts_sorted = np.repeat(grp_counts, grp_sizes)
    offsets = np.repeat(starts, grp_sizes)
    pos_in_grp = np.arange(n_offers, dtype=np.int32) - offsets.astype(np.int32)
    ranks_sorted = np.minimum(pos_in_grp, 4)
    ranks = np.empty(n_offers, dtype=np.int32)
    counts = np.empty(n_offers, dtype=np.int32)
    ranks[order] = ranks_sorted
    counts[order] = counts_sorted
    return np.column_stack((mv, nz_l.astype(np.int32), ranks, counts, ctx)).astype(np.int32, copy=False)


def _validate_X(X: np.ndarray, allow_empty: bool = False) -> np.ndarray:
    X_arr = np.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[1] != N_FEATURES or X_arr.dtype == np.bool_ or X_arr.dtype.kind not in "iu":
        raise ValueError("expected integer X with shape [N, 5]")
    if X_arr.shape[0] == 0:
        if allow_empty:
            return np.empty((0, N_FEATURES), dtype=np.int64)
        raise ValueError("empty feature matrix")
    for col, width in enumerate(GROUP_WIDTHS):
        vals = X_arr[:, col]
        out_of_range = (vals > width - 1).any() if vals.dtype.kind == "u" else ((vals < 0).any() or (vals >= width).any())
        if out_of_range:
            raise ValueError(f"feature column {col} out of range [0, {width})")
    return X_arr.astype(np.int64, copy=False)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit(X: np.ndarray, y: np.ndarray, l2_penalty: float = L2_PENALTY, max_iter: int = 35, tol: float = 1e-10) -> np.ndarray:
    """Fit ridge binomial logistic additive model with exact 103-param Newton."""
    X_idx = _validate_X(X, allow_empty=False)
    y_raw = np.asarray(y)
    if y_raw.ndim != 1:
        raise ValueError("y must be a 1D array")
    y_arr = y_raw
    if y_arr.shape[0] != X_idx.shape[0]:
        raise ValueError("X and y row counts must match")
    if y_arr.dtype == np.bool_:
        y_f = y_arr.astype(np.float64)
    elif y_arr.dtype.kind in "iu":
        if not np.all((y_arr == 0) | (y_arr == 1)):
            raise ValueError("y must contain binary 0/1 labels")
        y_f = y_arr.astype(np.float64, copy=False)
    else:
        raise ValueError("y must contain binary 0/1 bool or integer labels")
    if np.unique(y_f).shape[0] < 2:
        raise ValueError("y must contain both classes")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) <= 0:
        raise ValueError("max_iter must be a positive integer")
    l2_val = float(l2_penalty)
    tol_val = float(tol)
    if not (np.isfinite(l2_val) and l2_val > 0.0):
        raise ValueError("l2_penalty must be positive and finite")
    if not (np.isfinite(tol_val) and tol_val > 0.0):
        raise ValueError("tol must be positive and finite")
    n_obs = y_f.shape[0]
    cols = np.empty((n_obs, N_FEATURES + 1), dtype=np.int64)
    for col in range(N_FEATURES):
        cols[:, col] = X_idx[:, col] + GROUP_OFFSETS[col]
    cols[:, N_FEATURES] = N_PARAMS - 1
    penalty_diag = np.full(N_PARAMS, l2_val, dtype=np.float64)
    penalty_diag[N_PARAMS - 1] = 0.0
    theta = np.zeros(N_PARAMS, dtype=np.float64)

    def _obj(params: np.ndarray) -> float:
        eta = params[cols].sum(axis=1)
        loss = float((np.logaddexp(0.0, eta) - y_f * eta).sum())
        return loss + 0.5 * float(np.dot(penalty_diag * params, params))

    cur_obj = _obj(theta)
    n_cols = N_FEATURES + 1
    for _ in range(int(max_iter)):
        eta = theta[cols].sum(axis=1)
        prob = _sigmoid(eta)
        diff = prob - y_f
        grad = np.zeros(N_PARAMS, dtype=np.float64)
        for col in range(n_cols):
            grad += np.bincount(cols[:, col], weights=diff, minlength=N_PARAMS)
        grad += penalty_diag * theta
        hess = np.zeros((N_PARAMS, N_PARAMS), dtype=np.float64)
        weights = prob * (1.0 - prob)
        for i in range(n_cols):
            ci = cols[:, i]
            for j in range(i, n_cols):
                cj = cols[:, j]
                pair_idx = ci * N_PARAMS + cj
                block = np.bincount(pair_idx, weights=weights, minlength=N_PARAMS * N_PARAMS).reshape(N_PARAMS, N_PARAMS)
                hess += block
                if i != j:
                    hess += block.T
        hess[np.arange(N_PARAMS), np.arange(N_PARAMS)] += penalty_diag + 1e-12
        step = -np.linalg.solve(hess, grad)
        dec = float(-np.dot(grad, step))
        if abs(float(np.max(np.abs(grad)))) / n_obs < tol_val and dec < tol_val:
            return theta.astype(np.float32)
        step_size = 1.0
        accepted = False
        for _ in range(25):
            cand = theta + step_size * step
            cand_obj = _obj(cand)
            if cand_obj <= cur_obj + 1e-12 * max(1.0, abs(cur_obj)):
                theta = cand
                cur_obj = cand_obj
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            raise RuntimeError("Newton line search failed to converge")
    raise RuntimeError("Newton iterations exceeded max_iter without convergence")


def predict(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Predict 1D probabilities as np.float32 for feature matrix X [#offers, 5]."""
    X_idx = _validate_X(X, allow_empty=True)
    w_arr = np.asarray(weights)
    if w_arr.ndim != 1 or w_arr.shape != (N_PARAMS,) or w_arr.dtype.kind not in "f":
        raise ValueError(f"expected finite 1D float weights of shape ({N_PARAMS},)")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("weights must be finite")
    if X_idx.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    w64 = w_arr.astype(np.float64, copy=False)
    cols = np.empty((X_idx.shape[0], N_FEATURES + 1), dtype=np.int64)
    for col in range(N_FEATURES):
        cols[:, col] = X_idx[:, col] + GROUP_OFFSETS[col]
    cols[:, N_FEATURES] = N_PARAMS - 1
    eta = w64[cols].sum(axis=1)
    return _sigmoid(eta).astype(np.float32)


__all__ = [
    "GROUP_OFFSETS",
    "GROUP_WIDTHS",
    "L2_PENALTY",
    "MARGINS",
    "N_FEATURES",
    "N_PARAMS",
    "features",
    "fit",
    "predict",
]
