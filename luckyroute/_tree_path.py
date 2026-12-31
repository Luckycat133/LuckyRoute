from __future__ import annotations

import numpy as np


def _is_bool(v: object) -> bool:
    return isinstance(v, (bool, np.bool_))


def _int_vector(values: object, n: int, name: str) -> list[int]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.shape[0] != n or values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} must be 1-D integer array of len {n}")
        raw = values.tolist()
    elif isinstance(values, (list, tuple)):
        if len(values) != n:
            raise ValueError(f"{name} length != {n}")
        raw = list(values)
    else:
        raise ValueError(f"{name} must be list, tuple, or ndarray")
    if any(_is_bool(x) or not isinstance(x, (int, np.integer)) for x in raw):
        raise ValueError(f"{name} must contain non-bool integers")
    return [int(x) for x in raw]


def path_depths(parent_indices, n, node_depth=None) -> np.ndarray:
    """Validate host topology and compute uint32 tree depths (1<=n<=16)."""
    if _is_bool(n) or not isinstance(n, (int, np.integer)) or not (1 <= int(n) <= 16):
        raise ValueError("n must be integer in 1..16")
    n_int = int(n)
    parents = _int_vector(parent_indices, n_int, "parent_indices")
    if parents[0] != -1 or any(parents[i] < 0 or parents[i] >= i for i in range(1, n_int)):
        raise ValueError("invalid parent_indices topological order")
    depths = np.zeros(n_int, dtype=np.uint32)
    for i in range(1, n_int):
        depths[i] = depths[parents[i]] + np.uint32(1)
    if node_depth is not None and _int_vector(node_depth, n_int, "node_depth") != depths.tolist():
        raise ValueError("node_depth mismatch")
    return depths


def path_topk(keys, stage1, resident, parent_indices) -> np.ndarray:
    """Select top-k over the fixed roster and first-pass picks on each path."""
    keys_arr = np.asarray(keys)
    if keys_arr.ndim != 2 or keys_arr.dtype == np.bool_ or not np.issubdtype(keys_arr.dtype, np.floating) or not np.all(np.isfinite(keys_arr)):
        raise ValueError("keys must be finite 2-D float array")
    n, num_experts = keys_arr.shape
    depths = path_depths(parent_indices, n)
    parents = _int_vector(parent_indices, n, "parent_indices")
    res_arr = np.asarray(resident)
    if res_arr.ndim != 1 or res_arr.shape[0] != num_experts or res_arr.dtype != np.bool_:
        raise ValueError("resident must be 1-D bool array of shape (E,)")
    s1 = np.asarray(stage1)
    if s1.ndim != 2 or s1.shape[0] != n or s1.dtype == np.bool_ or not np.issubdtype(s1.dtype, np.integer):
        raise ValueError("stage1 must be 2-D integer array")
    k = s1.shape[1]
    if not (1 <= k <= num_experts) or np.any((s1 < 0) | (s1 >= num_experts)) or np.any(np.diff(np.sort(s1, axis=1), axis=1) == 0):
        raise ValueError("invalid stage1 bounds or duplicates")
    masks = np.empty((n, num_experts), dtype=bool)
    for i in range(n):
        masks[i] = res_arr if depths[i] == 0 else masks[parents[i]]
        masks[i, s1[i]] = True
    order = np.argsort(np.where(masks, -keys_arr, np.inf), axis=1, kind="mergesort")
    return np.ascontiguousarray(order[:, :k], dtype=np.uint32)


def path_visibility(parent_indices, n) -> np.ndarray:
    path_depths(parent_indices, n)
    masks = [0] * n
    for idx in range(n):
        parent = int(parent_indices[idx])
        own_bit = 1 << idx
        parent_mask = masks[parent] if parent >= 0 else 0
        masks[idx] = own_bit | parent_mask
    return np.asarray(masks, dtype=np.uint32)


def tree_selection(base, penalty, resident, rank_scale, k, batch_union, parent_indices):
    """Recover from each root-to-node path, or share across all rows without topology."""
    from luckyroute._dynamic_gates import _batch_topk_numpy

    first = _batch_topk_numpy(base, penalty, resident, rank_scale, k, batch_union and parent_indices is None, False)
    if batch_union and parent_indices is not None:
        return path_topk(base, first, resident, parent_indices)
    return first
