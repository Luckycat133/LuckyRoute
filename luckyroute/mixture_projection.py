"""Projection of native gate probabilities onto a chosen expert support.

Research only. This changes the *mixing rule*, unlike the serving policies
that reuse unmodified scores. NumPy validates inputs. MLX callers supply
finite gate inputs, positive native totals and a mask with at least k slots.
"""
from __future__ import annotations

import math

import numpy as np

from . import mass_guard as mg

RULES = ("gate", "uniform", "proportional", "substitutes")


def _validate(score):
    if (score.dtype not in (np.float32, np.float64)
            or not np.isfinite(score).all() or np.any(score < 0)):
        raise ValueError("expected finite nonnegative float32/64 scores")


def _normalize(raw, xp):
    total = xp.sum(raw, -1, keepdims=True)
    if xp is np and (not np.isfinite(total).all() or np.any(total <= 0)):
        raise ValueError("expected positive finite native totals")
    return raw / total


def _parts(native, score, selected, xp):
    """Return p on selected IDs, omitted probability, and added-slot flags."""
    p = _normalize(xp.take_along_axis(score, native, -1), xp)
    match = selected[:, :, None] == native[:, None, :]
    keep = xp.sum(p[:, None, :] * match, -1)
    missing = xp.sum(xp.where(xp.any(match, axis=1), 0., p), -1, keepdims=True)
    return keep, missing, ~xp.any(match, axis=-1)


def coefficients(native, score, selected, mode="uniform", *, xp=np):
    """Normalized coefficients in selected order, with TV against native.

    The uniform rule uniquely minimizes squared coefficient error on the
    specified support. All three redistribution rules achieve minimum TV.
    The gate control simply normalizes the scores of the selected experts.
    """
    if (mode not in RULES or score.ndim != 2 or native.ndim != 2
            or native.shape != selected.shape or len(score) != len(native)
            or not len(native) or not 1 <= native.shape[1] <= score.shape[1]):
        raise ValueError("expected row-aligned [T,k] supports and [T,E] scores")
    if xp is np:
        _validate(score)
        for ids in (native, selected):
            if (ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= score.shape[1]).any()
                    or not np.all(np.diff(np.sort(ids, axis=-1), axis=-1))):
                raise ValueError("expected distinct expert IDs in range")
    keep, u, new = _parts(native, score, selected, xp)
    if mode == "uniform":
        return keep + u / selected.shape[1], u[:, 0]
    raw = xp.take_along_axis(score, selected, -1)
    mask = new if mode == "substitutes" else xp.ones_like(new)
    active = xp.where(mask, raw, 0.)
    total = xp.sum(active, -1, keepdims=True)
    # At zero assigned score share uniformly among the allowed recipients.
    # There are no recipients and no missing mass on unchanged supports.
    share = xp.where(total > 0, active / xp.where(total > 0, total, 1.),
                     mask.astype(score.dtype) /
                     xp.maximum(xp.sum(mask, -1, keepdims=True), 1).astype(score.dtype))
    if mode == "gate":
        return share, 0.5 * (u[:, 0] + xp.sum(xp.abs(share - keep), -1))
    return keep + u * share, u[:, 0]


def _check_inputs(keys, score, hot, k, width, cap, xp):
    if (keys.ndim != 2 or keys.shape != score.shape or hot.shape != (keys.shape[1],)
            or type(k) is not int or not 1 <= k <= keys.shape[1] or type(width) is not int
            or not len(keys) or width < 1 or len(keys) % width or isinstance(cap, (bool, np.bool_))
            or not 0 <= cap <= 1):
        raise ValueError("expected complete blocks, a valid k and TV cap")
    if xp is np:
        _validate(score)
        if (keys.dtype.kind != "f" or not np.isfinite(keys).all() or hot.dtype != np.bool_
                or hot.sum() < k):
            raise ValueError("expected finite floating keys and at least k resident IDs")


def _prices(keys, score, hot, k, cap, xp):
    """Return native IDs sorted for omission, and the fee at which each drops."""
    native = mg._top(xp, keys, k)
    p = _normalize(xp.take_along_axis(score, native, -1), xp)
    # Reverse first so equal probabilities drop the lower priority key first.
    order = mg._top(xp, -xp.where(hot[native], float("inf"), p)[:, ::-1], k)
    ids = xp.take_along_axis(native[:, ::-1], order, -1)
    v = xp.take_along_axis(p[:, ::-1], order, -1)
    u = xp.cumsum(v, axis=-1)
    prev = xp.concatenate([xp.zeros_like(u[:, :1]), u[:, :-1]], axis=-1)
    marginal = v * (v + (v + 2. * prev) / k)
    if cap < 1.:
        marginal = xp.where(u <= cap, marginal, float("inf"))
    return native, ids, xp.where(hot[ids], 0., marginal)


def select(keys, score, hot, k, fee, width, cap=1., *, xp=np):
    """Minimize squared discrepancy + fee per cold ID, then restore paid IDs.

    The first pass is optimal for the *individual row* under a TV constraint
    when mixing with the uniform rule. Recovery preserves the union, never
    raises either distance and uses no later row. All fillers are resident.
    """
    _check_inputs(keys, score, hot, k, width, cap, xp)
    if isinstance(fee, (bool, np.bool_)) or not math.isfinite(fee) or fee < 0.:
        raise ValueError("expected a finite nonnegative fee")
    native, ids, critical = _prices(keys, score, hot, k, cap, xp)
    n = keys.shape[1]
    requests = xp.where(critical > fee, ids, n)
    seen = mg.visible_prefix(requests, n + 1, width, xp=xp)[:, :n]
    eligible = hot | (seen & mg.membership(native, n, xp=xp))
    return mg._top(xp, xp.where(eligible, keys, -float("inf")), k)


def critical_fees(keys, score, hot, k, width, cap=1.):
    """CPU. Union at any fee equals count(critical > fee), infinities included."""
    _check_inputs(keys, score, hot, k, width, cap, np)
    _, ids, cost = _prices(keys, score, hot, k, cap, np)
    full = np.zeros_like(score)
    np.put_along_axis(full, ids, cost, axis=-1)
    peak = full.reshape(-1, width, len(hot)).max(axis=1)
    return peak[peak > 0]
