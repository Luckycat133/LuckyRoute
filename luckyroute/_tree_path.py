from __future__ import annotations
import numpy as np

def _vec(v, n, name):
    raw = v.tolist() if isinstance(v, np.ndarray) else list(v) if isinstance(v, (list, tuple)) else None
    if raw is None or len(raw) != n or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in raw): raise ValueError(name)
    if isinstance(v, np.ndarray) and (v.ndim != 1 or v.dtype == np.bool_ or not np.issubdtype(v.dtype, np.integer)): raise ValueError(name)
    return [int(x) for x in raw]

def path_depths(parent_indices, n, node_depth=None) -> np.ndarray:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not (1 <= int(n) <= 16): raise ValueError("n")
    p = _vec(parent_indices, int(n), "parent_indices")
    if p[0] != -1 or any(p[i] < 0 or p[i] >= i for i in range(1, int(n))): raise ValueError("topo")
    d = np.zeros(int(n), dtype=np.uint32)
    for i in range(1, int(n)): d[i] = d[p[i]] + np.uint32(1)
    if node_depth is not None and _vec(node_depth, int(n), "node_depth") != d.tolist(): raise ValueError("depth")
    return d

def path_topk(keys, stage1, resident, parent_indices) -> np.ndarray:
    k_arr, r_arr, s1 = np.asarray(keys), np.asarray(resident), np.asarray(stage1)
    if k_arr.ndim != 2 or k_arr.dtype == np.bool_ or not np.issubdtype(k_arr.dtype, np.floating) or not np.all(np.isfinite(k_arr)): raise ValueError("keys")
    n, e = k_arr.shape; d = path_depths(parent_indices, n); p = _vec(parent_indices, n, "parent_indices")
    if r_arr.shape != (e,) or r_arr.dtype != np.bool_ or s1.ndim != 2 or s1.shape[0] != n or s1.dtype == np.bool_ or not np.issubdtype(s1.dtype, np.integer): raise ValueError("args")
    k = s1.shape[1]
    if not (1 <= k <= e) or np.any((s1 < 0) | (s1 >= e)) or np.any(np.diff(np.sort(s1, axis=1), axis=1) == 0): raise ValueError("s1")
    m = np.empty((n, e), dtype=bool)
    for i in range(n): m[i] = r_arr if d[i] == 0 else m[p[i]]; m[i, s1[i]] = True
    return np.ascontiguousarray(np.argsort(np.where(m, -k_arr, np.inf), axis=1, kind="mergesort")[:, :k], dtype=np.uint32)

def path_visibility(parent_indices, n) -> np.ndarray:
    path_depths(parent_indices, n); masks = [0] * n
    for i, par in enumerate(parent_indices): masks[i] = (1 << i) | (masks[int(par)] if int(par) >= 0 else 0)
    return np.asarray(masks, dtype=np.uint32)

def tree_selection(base, penalty, resident, rank_scale, k, batch_union, parent_indices):
    from luckyroute._dynamic_gates import _batch_topk_numpy
    first = _batch_topk_numpy(base, penalty, resident, rank_scale, k, batch_union and parent_indices is None, False)
    return path_topk(base, first, resident, parent_indices) if (batch_union and parent_indices is not None) else first
