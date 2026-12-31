"""CPU reference causal feedback pacing rule for prefetch staging."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


def _check_prob(val: float) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError("bool is not a valid probability")
    x = float(val)
    if math.isnan(x) or x < 0.0 or x > 1.0 or math.isinf(x):
        raise ValueError("probability must be finite in [0, 1]")
    return x


def _check_nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be nonnegative")
    return iv


def cutoff(
    tau: Optional[float],
    target: int,
    credit: int,
) -> Optional[float]:
    """Compute causal score cutoff from static tau, target, and credit."""
    t = _check_nonneg_int(target, "target")
    c = _check_nonneg_int(credit, "credit")
    if tau is None:
        return None
    p = _check_prob(tau)
    if t == 0 or p == 0.0 or p == 1.0 or c == t:
        return p
    q = 2.0 ** max(-1.0, min(1.0, 1.0 - (c / t)))
    denom = 1.0 - p + p * q
    if denom == 0.0:
        return p
    return (p * q) / denom


def _validate_ranked(ranked: Sequence[float]) -> Tuple[Tuple[float, ...], int]:
    seen_neg_inf = False
    prev: Optional[float] = None
    finite_vals = []
    for raw in ranked:
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError("bool is not a valid score")
        x = float(raw)
        if math.isnan(x):
            raise ValueError("NaN score not allowed")
        if math.isinf(x):
            if x > 0.0:
                raise ValueError("+inf score not allowed")
            seen_neg_inf = True
            continue
        if seen_neg_inf:
            raise ValueError("non-trailing -inf in ranked scores")
        if x < 0.0 or x > 1.0:
            raise ValueError("score out of [0, 1]")
        if prev is not None and x > prev:
            raise ValueError("scores must be descending")
        prev = x
        finite_vals.append(x)
    return tuple(finite_vals), len(finite_vals)


def take(
    ranked: Sequence[float],
    tau: Optional[float],
    target: int,
    credit: int,
) -> Tuple[int, int]:
    """Causal prefix decision: returns (k, withheld) without labels or demand."""
    c = _check_nonneg_int(credit, "credit")
    vals, _ = _validate_ranked(ranked)
    thr = cutoff(tau, target, c)
    if thr is None:
        count = len(vals)
    else:
        count = sum(1 for v in vals if v > thr)
    k = count if count < c else c
    return int(k), int(count - k)


def replay(base, values, success, tau, target) -> dict:
    """Replay causal feedback staging over blocks and layers."""
    base_arr = np.asarray(base)
    val_arr = np.asarray(values)
    succ_arr = np.asarray(success)

    if base_arr.ndim != 2 or val_arr.ndim != 3 or succ_arr.shape != val_arr.shape:
        raise ValueError("invalid array shapes")
    if base_arr.dtype == np.bool_ or base_arr.dtype.kind not in "iu":
        raise ValueError("base must be integer")
    if succ_arr.dtype != np.bool_:
        raise ValueError("success must be bool")
    blocks, layers = base_arr.shape
    if blocks == 0 or layers < 2:
        raise ValueError("base must have blocks > 0 and layers >= 2")
    v_blocks, v_layers, slots = val_arr.shape
    if v_blocks != blocks or v_layers != layers - 1 or slots not in (1, 3):
        raise ValueError("invalid values shape or slot cap")
    if val_arr.dtype == np.bool_ or val_arr.dtype.kind != "f":
        raise ValueError("values must be floating point")
    if np.isnan(val_arr).any():
        raise ValueError("invalid values dtype or NaN")
    if (base_arr < 0).any():
        raise ValueError("base must be nonnegative")
    if np.any(succ_arr.sum(axis=-1) > base_arr[:, 1:]):
        raise ValueError("per-layer hits exceed base demand")
    if np.any(np.isposinf(val_arr)):
        raise ValueError("+inf score not allowed")
    finite_mask = np.isfinite(val_arr)
    if np.any((val_arr < 0.0) & finite_mask) or np.any((val_arr > 1.0) & finite_mask):
        raise ValueError("score out of [0, 1]")
    if np.any(val_arr[:, :, :-1] < val_arr[:, :, 1:]):
        raise ValueError("scores must be descending")
    neg_inf = np.isneginf(val_arr)
    if slots > 1 and np.any(neg_inf[:, :, :-1] & finite_mask[:, :, 1:]):
        raise ValueError("non-trailing -inf in ranked scores")
    if np.any(succ_arr & ~finite_mask):
        raise ValueError("success flag on non-finite score")

    base_list = [[int(x) for x in row] for row in base_arr.tolist()]
    val_list = val_arr.tolist()
    succ_list = succ_arr.tolist()

    demand = 0
    covered = 0
    wasted = 0
    withheld = 0

    for b in range(blocks):
        demand += base_list[b][0]
        for l in range(layers - 1):
            credit = demand // 20 - wasted
            if credit < 0:
                raise AssertionError("dispatch budget exceeded")
            k, wh = take(val_list[b][l], tau, target, credit)
            withheld += wh
            hits = sum(1 for s in succ_list[b][l][:k] if s)
            covered += hits
            wasted += k - hits
            demand += base_list[b][l + 1]
            if wasted > demand // 20:
                raise AssertionError("settled waste budget exceeded")

    return {
        "demand": int(demand),
        "covered": int(covered),
        "wasted": int(wasted),
        "withheld": int(withheld),
    }
