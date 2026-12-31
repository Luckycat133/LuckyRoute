"""Causal lookup for one-step expert staging, independent of LFU updates.

All inputs to a lookup are available before the target demand. The fixed
roster describes routing preferences at initialization, not the cache
state. Filter current residents before ranking and estimating rates.
"""
from __future__ import annotations

import numpy as np

MARGINS = (-10, -3, 0, 1, 3, 6, 10, 20, 40, 60, 80, 95, 110)
COARSE = 3 * (len(MARGINS) + 1)
N_CELLS = COARSE * 8
PRIOR = 16


def features(votes, margin, original, recent, previous):
    """Encode forecast signals, with one bit per contextual attribute.

    votes and margin include only forecasts for layers with an upstream
    signal. Any zero-vote cell is a placeholder, never a candidate.
    """
    if (votes.dtype.kind not in "iu" or not votes.size or (votes < 0).any()
            or votes.shape != margin.shape or margin.dtype != np.int8
            or any(x.dtype != np.bool_ for x in (original, recent, previous))
            or recent.shape != votes.shape or previous.shape != votes.shape
            or original.shape != votes.shape[-2:] or votes.ndim < 2):
        raise ValueError("invalid forecast signals")
    votes_bin = np.clip(votes, 1, 3).astype(np.int16) - 1
    m = np.searchsorted(MARGINS, margin, side="right").astype(np.int16)
    return (3*m + votes_bin)*8 + 4*original + 2*recent + previous


def fit(cells, offered, needed):
    """Fit on calibration spans only. Return float32 [target layers, 336]."""
    if (not cells.size or cells.ndim < 2 or cells.dtype.kind not in "iu"
            or cells.min() < 0 or cells.max() >= N_CELLS
            or cells.shape != offered.shape or cells.shape != needed.shape
            or offered.dtype != np.bool_ or needed.dtype != np.bool_):
        raise ValueError("invalid calibration cells or masks")
    layers = cells.shape[-2]

    def tally(mask):
        idx = np.arange(layers)[:, None] * N_CELLS + cells.astype(np.int64)
        return np.bincount(idx[mask], minlength=layers*N_CELLS).reshape(layers, COARSE, 8)

    n, h = tally(offered), tally(offered & needed)
    pooled = (h.sum(axis=(0, 2), keepdims=True)+1)/(n.sum(axis=(0, 2), keepdims=True)+2)
    layer = (h.sum(axis=2, keepdims=True)+PRIOR*pooled)/(n.sum(axis=2, keepdims=True)+PRIOR)
    context = (h.sum(axis=0, keepdims=True)+PRIOR*pooled)/(n.sum(axis=0, keepdims=True)+PRIOR)
    post = (h + PRIOR*(layer + context)/2)/(n + PRIOR)
    return post.reshape(layers, N_CELLS).astype(np.float32)

