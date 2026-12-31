"""Recover on fixed shortlists from live verifier inputs.

A row's original IDs outrank all its substitutes. Each shortlist must be
in original-key order, including deterministic ties. No scores, prompt
tokens, fetched weights or future activations are needed for this audit.
"""
from __future__ import annotations

import numpy as np


def _ids(array):
    if (not isinstance(array, np.ndarray) or array.dtype.kind not in "iu"
            or array.ndim != 3 or not all(array.shape) or array.min() < 0
            or (np.diff(np.sort(array, axis=-1), axis=-1) == 0).any()):
        raise ValueError("expected distinct nonnegative IDs in (positions, layers, k)")


def recover(native, proposed, scope):
    """Return original-key ordered IDs for the specified proposal visibility."""
    _ids(native)
    _ids(proposed)
    if scope not in ("prefix", "all") or native.shape != proposed.shape or native.dtype != proposed.dtype:
        raise ValueError("incompatible shortlists or visibility")
    n, layers, k = native.shape
    visible = (native[:, None, :, :, None] == proposed[None, :, :, None, :]).any(-1)
    if scope == "prefix":
        visible &= np.tri(n, dtype=bool)[:, :, None, None]
    allowed = visible.any(axis=1)
    substitutes = ~(proposed[..., None] == native[..., None, :]).any(axis=-1)
    pool = np.concatenate((native, proposed), axis=2)
    mask = np.concatenate((allowed, substitutes), axis=2)
    out = pool[mask & (np.cumsum(mask, axis=2) <= k)]
    return out.reshape(n, layers, k)


def compare(native, proposed, actual, accepted):
    """accepted counts retained inputs including the anchor, before output truncation."""
    if type(accepted) is not int or not 1 <= accepted <= len(native):
        raise ValueError("accepted inputs must include one anchor")
    _ids(actual)
    expected = recover(native, proposed, "prefix")
    if not np.array_equal(expected, actual):
        raise ValueError("observed decisions differ from the causal replay")
    ref = recover(native[:accepted], proposed[:accepted], "prefix")
    if not np.array_equal(ref, expected[:accepted]):
        raise AssertionError("causal choices depended on the rejected suffix")
    full = recover(native, proposed, "all")[:accepted]
    shorter = recover(native[:accepted], proposed[:accepted], "all")
    changed = (full != shorter).any(axis=-1)
    alt = (full != ref).any(axis=-1)
    return {
        "width": len(native), "accepted": accepted, "layers": int(native.shape[1]),
        "changed_layer_rows": int(changed.sum()), "changed_positions": int(changed.any(1).sum()),
        "changed_last_layers": int(changed[-1].sum()), "changed_by_layer": changed.sum(0).tolist(),
        "all_vs_prefix_layer_rows": int(alt.sum()), "all_vs_prefix_positions": int(alt.any(1).sum()),
    }

