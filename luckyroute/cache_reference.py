"""Fixed-mask adaptations of Max Rank and Cache-Prior, arXiv:2412.00099.

Use DeepSeek selection keys for ranking, keep output IDs in original key
order and leave mixture normalization to the model. The caller calibrates
the per-layer mean range on a separate trace.
"""
from __future__ import annotations

import math

import numpy as np

from .mass_guard import _top, membership


def _validate(keys, resident, k, m, j, xp):
    if (keys.ndim != 2 or not keys.shape[0] or resident.shape != (keys.shape[1],)
            or any(type(v) is not int for v in (k, m, j)) or not 0 <= j <= k <= m <= keys.shape[1]
            or k == 0 or resident.dtype != xp.bool_):
        raise ValueError("expected [N,E] keys, a boolean [E] mask, and 0 <= j <= k <= m <= E with k positive")
    if xp is np and (keys.dtype.kind != "f" or not np.isfinite(keys).all()):
        raise ValueError("expected finite floating point keys")


def max_rank(keys, resident, k, m, j=1, *, xp=np):
    """Protect the first j IDs and promote residents among the first m."""
    _validate(keys, resident, k, m, j, xp)
    # No ID beyond m can be selected. Stable ties within each class retain
    # the original rank. Sort the chosen ranks before gathering IDs.
    order = _top(xp, keys, m)
    rank = xp.arange(m)[None, :]
    group = xp.where(rank < j, 0, xp.where(resident[order], 1, 2))
    selected = _top(xp, -(m * group + rank), k)
    return xp.take_along_axis(order, xp.sort(selected, axis=1), axis=1)


def cache_prior(keys, resident, k, boost, j=1, *, xp=np):
    """Boost all resident and protected keys by the same layer-specific amount."""
    _validate(keys, resident, k, k, j, xp)
    if xp is not np and hasattr(boost, "shape"):
        if boost.shape != ():
            raise ValueError("expected a scalar boost")
    elif type(boost) not in (float, int) or not math.isfinite(boost) or boost < 0:
        raise ValueError("expected a finite nonnegative boost")
    eligible = resident
    if j:
        eligible = eligible | membership(_top(xp, keys, j), keys.shape[1], xp=xp)
    adjusted = keys + boost * eligible.astype(keys.dtype)
    # Sort IDs first so equal original keys always prefer the lower expert.
    chosen = xp.sort(_top(xp, adjusted, k), axis=1)
    order = _top(xp, xp.take_along_axis(keys, chosen, axis=1), k)
    return xp.take_along_axis(chosen, order, axis=1)
