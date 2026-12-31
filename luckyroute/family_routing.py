"""Fixed-roster controls for multi-family teacher-forced comparisons.

Ranking uses the model's native unpenalized set to resolve ties at the
boundary. We never use a rank transformation as a mixing score. All callers
supply one sequence, valid native top-k IDs and a single layer's mask.
"""
from __future__ import annotations

import numpy as np

from . import mass_guard as mg, paid_guard, subset_guard

MODES = ("exact", "uniform", "uniform_recover", "parallel_first", "parallel", "paid", "sorted_frequency")


def ordered_keys(z, native, *, xp=np):
    """Strict ranks for an ungrouped native top-k. Prefer native members on a tie."""
    if z.ndim != 2 or native.ndim != 2 or native.shape[0] != len(z) or not 1 <= native.shape[1] <= z.shape[1]:
        raise ValueError("expected native ID rows and corresponding keys")
    experts = z.shape[1]
    if xp is np and (native.dtype.kind not in "iu" or (native < 0).any() or (native >= experts).any()
                     or not np.isfinite(z).all() or (np.diff(np.sort(native, axis=1), axis=1) == 0).any()):
        raise ValueError("invalid selection keys or native IDs")
    mask = mg.membership(native, experts, xp=xp)
    if xp is np and np.any(np.min(np.where(mask, z, np.inf), axis=1) <
                            np.max(np.where(mask, -np.inf, z), axis=1)):
        raise ValueError("native selection is not a top-k of the supplied keys")
    # No strict key order changes because every member already ranks at least
    # as high as every nonmember. The additive offset resolves cross-set ties.
    rank = xp.argsort(mg._top(xp, z, experts), axis=1).astype(xp.float32)
    return experts - rank + mask.astype(xp.float32) * experts


def gaps(z, curve, resident, *, xp=np):
    """At positive penalty d cold rank j survives iff its key gap exceeds d.

    Ranks are zero-based. It competes with resident rank k-1-j. Missing
    substitutes have an infinite gap. Ignore the padded cold suffix.
    """
    k = curve.cold.shape[1]
    j = xp.arange(k)[None, :]
    differences = xp.take_along_axis(z, curve.cold, -1) - xp.take_along_axis(z, curve.hot[:, ::-1], -1)
    critical = xp.where(k-1-j < xp.sum(resident), differences, float("inf"))
    return xp.where(j < curve.count, critical, -float("inf"))


def penalty_thresholds(z, curve, resident, width):
    """Maximum survival gap per (block, cold ID). Used on calibration rows only."""
    if type(width) is not int or width < 1 or len(z) % width:
        raise ValueError("expected whole blocks")
    values = gaps(z, curve, resident)
    row, j = np.nonzero(np.arange(values.shape[1])[None, :] < curve.count)
    table = np.full((len(z)//width, z.shape[1]), -1., dtype=np.float64)
    np.maximum.at(table, (row//width, curve.cold[row, j]), values[row, j])
    return table[table >= 0.]


def match_penalty(values, target):
    """Nearest attainable count on the float32 grid, preferring smaller penalties.

    At zero we retain even a native member tied with a nonmember. A tiny
    positive penalty removes all zero-gap cold IDs. Infinities never leave.
    """
    values = np.asarray(values, dtype=np.float32)
    if (values.ndim != 1 or np.isnan(values).any() or (values < 0).any()
            or type(target) is not int or not 0 <= target <= len(values)):
        raise ValueError("unexpected gaps or calibration target")
    sorted_gaps = np.sort(values)
    tiny = np.finfo(np.float32).tiny
    options = np.unique(np.maximum(sorted_gaps[np.isfinite(sorted_gaps)], tiny))
    counts = len(values) - np.searchsorted(sorted_gaps, options, side="right")
    idx = int(np.argmin(np.abs(np.r_[len(values), counts] - target)))
    return (0., len(values)) if not idx else (float(options[idx-1]), int(counts[idx-1]))


def choose(mode, z, scores, native, resident, tau, penalty, width, *, xp=np):
    """Return chosen IDs. Preserve native order exactly if the selected set is unchanged."""
    if (mode not in MODES or type(width) is not int or not 1 <= width <= 16 or z.shape[0] % width
            or not 0 <= tau < 1 or not 0 <= penalty < float("inf")):
        raise ValueError("invalid comparison or controls")
    if mode == "exact":
        return native
    k, e = native.shape[-1], z.shape[-1]
    order = ordered_keys(z, native, xp=xp)
    if mode in ("paid", "sorted_frequency"):
        fn = paid_guard.select_paid if mode == "paid" else subset_guard.select_sorted
        extra = {"frequency": True} if mode == "sorted_frequency" else {}
        ids = fn(order, scores, resident, k, tau, width, xp=xp, **extra)
    else:
        curve = mg.frontier(order, scores, resident, k, xp=xp)
        if mode.startswith("uniform"):
            if penalty == 0:
                return native
            survives = gaps(z, curve, resident, xp=xp) > penalty
            requested = xp.where(survives, curve.cold, e)
            visible = mg.visible_prefix(requested, e+1, width if mode == "uniform_recover" else 1, xp=xp)
            mask = resident | (visible[:, :-1] & mg.membership(native, e, xp=xp))
            ids = mg._top(xp, xp.where(mask, order, -float("inf")), k)
        else:
            ids = mg.select(order, curve, tau, width if mode == "parallel" else 1, xp=xp)
    same = xp.all(xp.take_along_axis(mg.membership(ids, e, xp=xp), native, -1), axis=1, keepdims=True)
    return xp.where(same, native, ids)
