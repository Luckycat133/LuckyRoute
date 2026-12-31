"""Exact hindsight allocation oracle for an exogenous fixed forecast ordering.

Forward DP proof:
For t in [0, T), B_t = sum_{i < t} base[i] (B_0 = 0), cap(t) = floor(rate * B_t / 100),
s_t = sizes[t], and p_{t,k} = sum_{j < k} success[t,j] (p_{t,0} = 0). Action k in [0, s_t]
is feasible from prior waste w iff w + k <= cap(t); nondecreasing cap(t) preserves
feasibility into w_next = w + (k - p_{t,k}) <= cap(t) <= cap(t+1). For k >= 1 with
not success[t,k-1], k is dominated by k-1 (same hits, larger reservation), so only
k=0 and hit-ending k need transitions. Dropping trailing misses after the last hit
leaves hits unchanged and strictly reduces waste by 1 per dropped miss, never hurting
later feasibility. dp_cur[w] tracks max hits at waste w; argmax(dp_cur) breaks ties
for minimum final waste. Vectorized time: O(T (b+1) (C+1)) with final cap C = total_cap
and max_w = min(C, sum_t s_t); space: O(T * (b + 1)) for cumulative prefixHits and input arrays plus O(T * (max_w + 1)) for backpointer traces. Offline analysis oracle only; never use in runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Sequence

import numpy as np

MAX_BACKPOINTER_CELLS = 64_000_000


@dataclass(frozen=True)
class OracleRecord:
    covered: int
    wasted: int
    takes: tuple[int, ...]
    cap_by_step: tuple[int, ...] = ()
    feasible: bool = True


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _validate_1d_nonneg_int(values: Any, name: str, expected_len: int | None = None) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.dtype == np.bool_ or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a 1D integer array")
        if expected_len is not None and values.shape[0] != expected_len:
            raise ValueError(f"base and {name} length mismatch")
        arr = values.astype(np.int64, copy=False)
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        if expected_len is not None and len(values) != expected_len:
            raise ValueError(f"base and {name} length mismatch")
        for v in values:
            _check_int(v, name)
        arr = np.asarray(values, dtype=np.int64) if values else np.empty(0, dtype=np.int64)
    else:
        raise ValueError(f"{name} must be a 1D sequence or NumPy integer array")
    if arr.size and (arr < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    return arr


def _validate_success(success: Any, t_len: int, b_max: int, base: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    if isinstance(success, np.ndarray):
        if success.ndim != 2 or success.dtype != np.bool_ or success.shape != (t_len, b_max):
            raise ValueError(f"success must be a 2D bool array with shape {(t_len, b_max)}")
        arr = success
    else:
        if not isinstance(success, Sequence) or isinstance(success, (str, bytes)) or len(success) != t_len:
            raise ValueError("success must be a 2D boolean sequence")
        rows = []
        for row in success:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != b_max:
                raise ValueError("success inner length mismatch")
            for cell in row:
                if type(cell) is not bool and not isinstance(cell, np.bool_):
                    raise ValueError("success entries must be bool")
            rows.append(row)
        arr = np.asarray(rows, dtype=np.bool_) if t_len else np.empty((0, b_max), dtype=np.bool_)
    if t_len and b_max:
        if (arr & (np.arange(b_max)[None, :] >= sizes[:, None])).any():
            raise ValueError("success must be False after sizes[t]")
        if (arr.sum(axis=1) > base).any():
            raise ValueError("success count per step must not exceed base[t]")
    return arr


def solve(
    base: Sequence[int] | np.ndarray,
    sizes: Sequence[int] | np.ndarray,
    success: Sequence[Sequence[bool]] | np.ndarray,
    rate: int = 5,
) -> OracleRecord:
    """Compute exact hindsight allocation maximizing covered hits, tie-breaking min wasted."""
    rate_int = _check_int(rate, "rate")
    if rate_int < 0:
        raise ValueError("rate must be a nonnegative integer")
    base_arr = _validate_1d_nonneg_int(base, "base")
    t_len = int(base_arr.shape[0])
    sizes_arr = _validate_1d_nonneg_int(sizes, "sizes", expected_len=t_len)
    if t_len == 0:
        if isinstance(success, np.ndarray):
            if success.ndim != 2 or success.dtype != np.bool_ or success.shape[0] != 0:
                raise ValueError("empty success must be 2D bool with shape (0, B)")
        elif not isinstance(success, Sequence) or isinstance(success, (str, bytes)) or len(success) != 0:
            raise ValueError("empty success must be empty")
        return OracleRecord(covered=0, wasted=0, takes=(), cap_by_step=(), feasible=True)

    if isinstance(success, np.ndarray):
        if success.ndim != 2 or success.dtype != np.bool_:
            raise ValueError("success must be a 2D boolean NumPy array")
        b_max = int(success.shape[1])
    else:
        if not isinstance(success, Sequence) or isinstance(success, (str, bytes)) or len(success) != t_len:
            raise ValueError("success must be a 2D boolean sequence")
        first = success[0]
        if not isinstance(first, Sequence) or isinstance(first, (str, bytes)):
            raise ValueError("success must be a 2D boolean sequence")
        b_max = len(first)
    if b_max == 0 and (sizes_arr > 0).any():
        raise ValueError("sizes > 0 requires success width > 0")
    if b_max > 0 and (sizes_arr > b_max).any():
        raise ValueError("sizes[t] must not exceed success width")
    succ_arr = _validate_success(success, t_len, b_max, base_arr, sizes_arr)

    cap_by_step: list[int] = [0] * t_len
    running_base = 0
    for t in range(t_len):
        cap_by_step[t] = (running_base * rate_int) // 100
        running_base += int(base_arr[t])
    total_cap = (running_base * rate_int) // 100
    total_actions = int(sum(int(s) for s in sizes_arr))
    max_w = min(total_cap, total_actions)

    width = max_w + 1
    if t_len * width > MAX_BACKPOINTER_CELLS:
        raise ValueError(f"DP backpointer workspace exceeds {MAX_BACKPOINTER_CELLS} cells")

    prefix_hits = np.zeros((t_len, b_max + 1), dtype=np.int64)
    if b_max:
        prefix_hits[:, 1:] = np.cumsum(succ_arr, axis=1, dtype=np.int64)

    dp_cur = np.full(width, -1, dtype=np.int64)
    dp_next = np.full(width, -1, dtype=np.int64)
    dp_cur[0] = 0
    act_dtype = np.min_scalar_type(b_max)
    act = np.zeros((t_len, width), dtype=act_dtype)

    for t in range(t_len):
        cap_t = cap_by_step[t]
        s_t = int(sizes_arr[t])
        dp_next[:] = dp_cur
        act[t].fill(0)
        for k in range(1, s_t + 1):
            if not bool(succ_arr[t, k - 1]):
                continue
            hits_k = int(prefix_hits[t, k])
            waste_k = k - hits_k
            hi = min(max_w, cap_t - k, max_w - waste_k)
            if hi < 0:
                continue
            src = dp_cur[: hi + 1]
            mask = src >= 0
            if not mask.any():
                continue
            cand = src + hits_k
            dst = dp_next[waste_k : waste_k + hi + 1]
            improve = mask & (cand > dst)
            if improve.any():
                dst[improve] = cand[improve]
                act_t = act[t, waste_k : waste_k + hi + 1]
                act_t[improve] = k
        dp_cur, dp_next = dp_next, dp_cur

    cap_tuple = tuple(cap_by_step)
    best_w = int(np.argmax(dp_cur))
    best_cov = int(dp_cur[best_w])
    if best_cov < 0:
        return OracleRecord(covered=0, wasted=0, takes=(0,) * t_len, cap_by_step=cap_tuple, feasible=False)
    takes_list = [0] * t_len
    w = best_w
    for t in range(t_len - 1, -1, -1):
        k = int(act[t, w])
        takes_list[t] = k
        if k > 0:
            w -= k - int(prefix_hits[t, k])
    takes = tuple(takes_list)

    # Independent feasibility and total verification.
    if w != 0:
        raise AssertionError(f"expected w == 0 after traceback, got {w}")
    run_base = 0
    run_waste = 0
    run_cov = 0
    for t in range(t_len):
        k = takes[t]
        s_t = int(sizes_arr[t])
        if not (0 <= k <= s_t):
            raise AssertionError(f"invalid take k={k} at t={t} (sizes={s_t})")
        if run_waste + k > (run_base * rate_int) // 100:
            raise AssertionError(f"infeasible traceback at t={t}")
        hits_k = int(succ_arr[t, :k].sum())
        run_cov += hits_k
        run_waste += k - hits_k
        run_base += int(base_arr[t])
    if (run_cov, run_waste) != (best_cov, best_w):
        raise AssertionError(
            f"replay mismatch: got ({run_cov}, {run_waste}), expected ({best_cov}, {best_w})"
        )
    return OracleRecord(covered=run_cov, wasted=run_waste, takes=takes, cap_by_step=cap_tuple, feasible=True)
