"""Uniform penalty followed by restricted causal restoration."""
from __future__ import annotations

import math

import numpy as np

from . import mass_guard as mg


def select_uniform(keys, resident, k, delta, width, *, xp=np):
    """Restore only original experts already requested in the same prefix."""
    if (keys.ndim != 2 or resident.shape != (keys.shape[1],)
            or type(k) is not int or not 1 <= k <= keys.shape[1]
            or not keys.shape[0] or type(width) is not int or width < 1 or keys.shape[0] % width
            or isinstance(delta, (bool, np.bool_)) or not np.isscalar(delta)
            or not isinstance(delta, (int, float, np.integer, np.floating))
            or not math.isfinite(delta) or delta < 0):
        raise ValueError("expected complete blocks, a valid k and nonnegative uniform penalty")
    if xp is np and (resident.dtype != np.bool_ or not np.isfinite(keys).all()):
        raise ValueError("expected finite keys and a boolean mask")
    experts = keys.shape[1]
    first = mg._top(xp, keys - float(delta) * (~resident).astype(xp.float32), k)
    exact = mg._top(xp, keys, k)
    eligible = mg.membership(first, experts, xp=xp) | (
        mg.visible_prefix(first, experts, width, xp=xp) & mg.membership(exact, experts, xp=xp))
    return mg._top(xp, xp.where(eligible, keys, -float("inf")), k)
