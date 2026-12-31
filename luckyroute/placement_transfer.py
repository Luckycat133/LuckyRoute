"""Deterministic CPU placement-transfer utilities for MoE routing."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple
import numpy as np

DEFAULT_WEIGHTS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9375, 1.0)


def _as_2d_float64(arr: object, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    out = raw.astype(np.float64, copy=False)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _as_int_counts(arr: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.ndim != ndim or any(s == 0 for s in raw.shape):
        raise ValueError(f"{name} must be a non-empty {ndim}D array")
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must contain integer counts")
    if np.any(raw < 0):
        raise ValueError(f"{name} must contain non-negative counts")
    # All additions (including held-out sums) must be exact in float64.
    if int(raw.max()) > 2**53 // raw.size:
        raise ValueError(f"{name} counts exceed safe magnitude")
    if not np.all(raw.any(axis=-1)):
        raise ValueError(f"{name} must record activity in every layer")
    return raw.astype(np.int64, copy=False)


def _normalize_rows(mat: np.ndarray, name: str) -> np.ndarray:
    totals = mat.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError(f"{name} must have positive row sums")
    return mat / totals


def rank_mask(counts: object, caps: Sequence[int]) -> np.ndarray:
    """Return boolean [L, E] mask selecting top-cap experts per layer, ties -> lower ID."""
    scores = _as_2d_float64(counts, "counts")
    if np.any(scores < 0.0):
        raise ValueError("counts must be non-negative")
    layers, experts = scores.shape
    if any(isinstance(c, (bool, np.bool_)) for c in np.asarray(caps, dtype=object).flat):
        raise ValueError("boolean capacity")
    caps_arr = np.asarray(caps)
    if caps_arr.ndim != 1 or caps_arr.shape[0] != layers:
        raise ValueError("caps must be a 1D sequence matching layer count")
    if caps_arr.dtype == bool or not np.issubdtype(caps_arr.dtype, np.integer):
        raise ValueError("caps must contain integers")
    caps_int = caps_arr.astype(np.int64, copy=False)
    if np.any(caps_int < 0) or np.any(caps_int > experts):
        raise ValueError("caps values must be in [0, E]")
    mask = np.empty((layers, experts), dtype=bool)
    ranks = np.argsort(-scores, axis=1, kind="stable")
    np.put_along_axis(mask, ranks, np.arange(experts) < caps_int[:, None], axis=1)
    return mask


def _blend_scores(src_norm: np.ndarray, trn_norm: np.ndarray, w: float) -> np.ndarray:
    return w * src_norm + (1.0 - w) * trn_norm


def transfer(
    source: object,
    chunks: object,
    caps: Sequence[int],
    weights: Iterable[float] = DEFAULT_WEIGHTS,
) -> Tuple[np.ndarray, float, Dict[float, int]]:
    """Select blended placement mask via LOOCV over local chunks and refit on all."""
    src = _as_int_counts(source, "source", 2)
    chk = _as_int_counts(chunks, "chunks", 3)
    n_chunks, layers, experts = chk.shape
    if n_chunks < 2:
        raise ValueError("chunks must have at least 2 chunks")
    if src.shape != (layers, experts):
        raise ValueError("source shape must match chunks[1:]")
    src_norm = _normalize_rows(src.astype(np.float64), "source")
    w_list = sorted({float(w) for w in weights})
    if not w_list or any((not np.isfinite(w)) or w < 0.0 or w > 1.0 for w in w_list):
        raise ValueError("weights must be finite floats in [0, 1]")
    chk_f = chk.astype(np.float64)
    total_by_chunk = chk_f.sum(axis=0)
    costs = dict.fromkeys(w_list, 0)
    for i, held_out in enumerate(chk_f):
        trn_norm = _normalize_rows(total_by_chunk - held_out, "training_counts")
        for w in w_list:
            mask_i = rank_mask(_blend_scores(src_norm, trn_norm, w), caps)
            costs[w] += int(held_out[~mask_i].sum())
    best_w = min(w_list, key=lambda w: (costs[w], w))
    full_norm = _normalize_rows(total_by_chunk, "observed_counts")
    best_mask = rank_mask(_blend_scores(src_norm, full_norm, best_w), caps)
    return best_mask, float(best_w), costs
