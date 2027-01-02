from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from luckyroute._tree_path import path_depths, tree_selection
def make_tree_depth_scale(max_depth: int = 16, anchor_scale: float = 0.85, depth_slope: float = 0.12, max_scale: float = 2.25) -> np.ndarray:
    return np.minimum(anchor_scale + depth_slope * np.arange(max(1, int(max_depth)), dtype=np.float32), max_scale).astype(np.float32)
def make_branch_confidence_scale(path_probs: np.ndarray, confidence_beta: float = 0.35) -> np.ndarray:
    return (1.0 + max(0.0, confidence_beta) * (1.0 - np.clip(np.asarray(path_probs, dtype=np.float32), 0.0, 1.0))).astype(np.float32)
def _select_topk_with_tiebreak(values: np.ndarray, topk: int) -> np.ndarray:
    return np.argsort(-np.asarray(values), axis=-1, kind="stable")[:, :topk].astype(np.uint32)
def _prep(arr, nb, ne, topk, node_depth, depth_scale, branch_weight, rank_scale, parent_indices):
    sq = arr.ndim == 1; x = arr[None, :] if sq else arr
    if parent_indices is not None:
        node_depth = path_depths(parent_indices, nb, node_depth)
        if isinstance(topk, (bool, np.bool_)) or not isinstance(topk, (int, np.integer)) or not 1 <= topk <= ne: raise ValueError(f"topk must be an integer in [1, {ne}], got {topk!r}")
    if nb > 16: raise ValueError(f"hotroute_tree_batch_union requires nb <= 16, got {nb}")
    nd = np.arange(nb, dtype=np.uint32) if node_depth is None else np.asarray(node_depth, dtype=np.uint32)
    ds = make_tree_depth_scale(max(16, int(np.max(nd)) + 1)) if depth_scale is None else np.asarray(depth_scale, dtype=np.float32)
    return sq, x, nd, ds, np.ones(nb, np.float32) if branch_weight is None else np.asarray(branch_weight, dtype=np.float32), np.ones(topk, np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
def _norm_weights(src, chosen, scale, norm):
    sel = np.take_along_axis(src, chosen.astype(np.int64), axis=-1).astype(np.float32)
    return (sel * (np.float32(scale) / (np.sum(sel, axis=-1, keepdims=True) + np.float32(1e-20)))).astype(np.float32) if norm else sel
def _pen(cp, nd, ds, bw, in_ram):
    return np.where(((~in_ram) & (cp > 0))[None, :], cp[None, :] * (ds[np.minimum(nd, np.uint32(len(ds) - 1))] * bw)[:, None], np.float32(0.0)).astype(np.float32)
def route_tree_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, node_depth=None, depth_scale=None, branch_weight=None, rank_scale=None, route_scale=1.0, batch_union=True, parent_indices=None) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.asarray(scores, dtype=np.float32); nb, ne = (1, sc.shape[0]) if sc.ndim == 1 else sc.shape
    sq, sc2, nd, ds, bw, rs = _prep(sc, nb, ne, topk, node_depth, depth_scale, branch_weight, rank_scale, parent_indices)
    st = np.asarray(slot_table); in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)
    chosen = tree_selection((sc2 + np.asarray(bias, dtype=np.float32)[None, :]).astype(np.float32), _pen(np.asarray(cold_pen, dtype=np.float32), nd, ds, bw, in_ram), in_ram, rs, topk, batch_union, parent_indices)
    out_w = _norm_weights(sc2, chosen, float(route_scale), True)
    return (chosen[0], out_w[0]) if sq else (chosen, out_w)
def route_softmax_tree_batch_union_numpy(logits, cold_pen, slot_table, topk, node_depth=None, depth_scale=None, branch_weight=None, rank_scale=None, batch_union=True, norm_topk_prob=True, parent_indices=None) -> Tuple[np.ndarray, np.ndarray]:
    lg = np.asarray(logits, dtype=np.float32); nb, ne = (1, lg.shape[0]) if lg.ndim == 1 else lg.shape
    sq, lg2, nd, ds, bw, rs = _prep(lg, nb, ne, topk, node_depth, depth_scale, branch_weight, rank_scale, parent_indices)
    st = np.asarray(slot_table); in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)
    ex = np.exp(np.maximum(lg2 - np.max(lg2, axis=-1, keepdims=True), np.float32(-80.0))).astype(np.float32)
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
    chosen = tree_selection(lg2, _pen(np.asarray(cold_pen, dtype=np.float32), nd, ds, bw, in_ram), in_ram, rs, topk, batch_union, parent_indices)
    return (chosen[0], out_w[0]) if sq else (chosen, out_w := _norm_weights(probs, chosen, 1.0, bool(norm_topk_prob)))
class TreeBatchUnionRouter:
    def __init__(self, anchor_scale: float = 0.85, depth_slope: float = 0.12, max_depth_scale: float = 2.25, confidence_beta: float = 0.35, rank_scales: Optional[Tuple[float, ...]] = None, batch_union: bool = True, max_depth: int = 16) -> None:
        self.depth_scale, self.confidence_beta, self.rank_scales, self.batch_union = make_tree_depth_scale(max_depth, anchor_scale, depth_slope, max_depth_scale), float(confidence_beta), rank_scales, bool(batch_union)
    def _rank_scale_vec(self, topk: int) -> np.ndarray:
        if self.rank_scales is None: return np.ones(topk, dtype=np.float32)
        return np.array(self.rank_scales, dtype=np.float32) if len(self.rank_scales) == topk else np.array([float(self.rank_scales[0])] + [1.0] * (topk - 1), dtype=np.float32)
    def _bw(self, n, path_probs): return np.ones(n, np.float32) if path_probs is None else make_branch_confidence_scale(path_probs, self.confidence_beta)
    def route_tree_scores(self, scores, bias, cold_pen, slot_table, topk, depths=None, path_probs=None, route_scale=1.0, parent_indices=None):
        return route_tree_batch_union_numpy(scores, bias, cold_pen, slot_table, topk, depths, self.depth_scale, self._bw(1 if scores.ndim == 1 else int(scores.shape[0]), path_probs), self._rank_scale_vec(topk), route_scale, self.batch_union, parent_indices)
    def route_tree_softmax(self, logits, cold_pen, slot_table, topk, depths=None, path_probs=None, norm_topk_prob=True, parent_indices=None):
        return route_softmax_tree_batch_union_numpy(logits, cold_pen, slot_table, topk, depths, self.depth_scale, self._bw(1 if logits.ndim == 1 else int(logits.shape[0]), path_probs), self._rank_scale_vec(topk), self.batch_union, norm_topk_prob, parent_indices)
