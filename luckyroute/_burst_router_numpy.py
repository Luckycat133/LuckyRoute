"""Submodule of luckyroute.burst_spec."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


def make_tree_depth_scale(
    max_depth: int = 16,
    anchor_scale: float = 0.85,
    depth_slope: float = 0.12,
    max_scale: float = 2.25,
) -> np.ndarray:
    """Build monotonic depth-weighted anchor protection schedule gamma_{depth(b)}.

    Anchor (depth=0) receives the lowest cold penalty (`anchor_scale < 1.0`) so
    guaranteed-committed tokens preserve exact specialist routing; deeper tree
    nodes face monotonically higher penalties (capped at `max_scale`) unless
    they free-ride in Stage 2 on experts already committed by the anchor/trunk.
    """
    d = np.arange(max(1, int(max_depth)), dtype=np.float32)
    return np.minimum(anchor_scale + depth_slope * d, max_scale).astype(np.float32)


def make_branch_confidence_scale(
    path_probs: np.ndarray,
    confidence_beta: float = 0.35,
) -> np.ndarray:
    """Compute per-node branch penalty multiplier from path probability.

    High-probability trunk nodes (p -> 1.0) get multiplier ~1.0; speculative
    low-probability leaves (p -> 0.0) get multiplier `1 + confidence_beta`,
    discouraging singleton cold SSD fetches on unlikely branches.
    """
    p = np.clip(np.asarray(path_probs, dtype=np.float32), 0.0, 1.0)
    return (np.float32(1.0) + np.float32(max(0.0, confidence_beta)) * (np.float32(1.0) - p)).astype(np.float32)


def _select_topk_with_tiebreak(values: np.ndarray, topk: int) -> np.ndarray:
    """Deterministic exact top-k matching Metal's `(val > best || (val == best && e < bi))`."""
    nb, ne = values.shape
    out = np.empty((nb, topk), dtype=np.uint32)
    for b in range(nb):
        # Stable argsort on (-values, expert_id) matches exact tie-break (smaller index wins)
        row = values[b]
        order = np.argsort(-row, kind="stable")[:topk]
        out[b] = order.astype(np.uint32)
    return out


def route_tree_batch_union_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    node_depth: Optional[np.ndarray] = None,
    depth_scale: Optional[np.ndarray] = None,
    branch_weight: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    batch_union: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU/NumPy reference for `hotroute_tree_batch_union` (score+bias routers).

    Supports NB <= 16 tree or burst verify nodes with:
      - Depth-weighted anchor protection gamma_{depth(b)}
      - Per-node branch confidence multiplier omega_b
      - Rank-aware Top-1 protection rank_scale[k]
      - 2-Stage Batch-Union Free-Ride routing (U_2 \\ R_L subseteq U_1 \\ R_L)
      - Bit-exact 0.0-ULP parity when cold_pen == 0
    """
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    nb, ne = sc.shape
    if nb > 16:
        raise ValueError(f"hotroute_tree_batch_union requires nb <= 16, got {nb}")

    b_vec = np.asarray(bias, dtype=np.float32)
    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)

    if node_depth is None:
        nd = np.arange(nb, dtype=np.uint32)
    else:
        nd = np.asarray(node_depth, dtype=np.uint32)
    if depth_scale is None:
        ds = make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1))
    else:
        ds = np.asarray(depth_scale, dtype=np.float32)
    if branch_weight is None:
        bw = np.ones(nb, dtype=np.float32)
    else:
        bw = np.asarray(branch_weight, dtype=np.float32)
    if rank_scale is None:
        rs = np.ones(topk, dtype=np.float32)
    else:
        rs = np.asarray(rank_scale, dtype=np.float32)

    base_v = (sc + b_vec[None, :]).astype(np.float32)
    clamped_d = np.minimum(nd, np.uint32(len(ds) - 1))
    node_scale = (ds[clamped_d] * bw).astype(np.float32)  # [nb]

    # Exact 0.0-ULP guarantee: resident experts or zero cold_pen always have exact 0.0f penalty
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1 = np.where(cold_mask[None, :], cp[None, :] * node_scale[:, None], np.float32(0.0)).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            bv_row = base_v[b]
            p_row = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), bv_row - rs[k] * p_row)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        has_cold = bool(np.any(picked & (~in_ram)))
        if has_cold:
            free_mask = in_ram | picked
            pen2 = np.where(free_mask[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    # Unperturbed weight normalization matching stock oMLX `_ROUTE` bit-for-bit
    out_w = np.empty((nb, topk), dtype=np.float32)
    rscale = np.float32(route_scale)
    eps = np.float32(1e-20)
    for b in range(nb):
        wsum = np.float32(0.0)
        for j in range(topk):
            wsum = np.float32(wsum + sc[b, int(chosen[b, j])])
        inv = np.float32(rscale / np.float32(wsum + eps))
        for j in range(topk):
            out_w[b, j] = np.float32(sc[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


def route_softmax_tree_batch_union_numpy(
    logits: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    node_depth: Optional[np.ndarray] = None,
    depth_scale: Optional[np.ndarray] = None,
    branch_weight: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU/NumPy reference for `hotroute_softmax_tree_batch_union` (Qwen4 softmax routers)."""
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]
    nb, ne = lg.shape
    if nb > 16:
        raise ValueError(f"hotroute_softmax_tree_batch_union requires nb <= 16, got {nb}")

    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)

    nd = np.arange(nb, dtype=np.uint32) if node_depth is None else np.asarray(node_depth, dtype=np.uint32)
    ds = (
        make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1))
        if depth_scale is None
        else np.asarray(depth_scale, dtype=np.float32)
    )
    bw = np.ones(nb, dtype=np.float32) if branch_weight is None else np.asarray(branch_weight, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    # Exact unperturbed softmax probabilities for output weighting
    max_l = np.max(lg, axis=-1, keepdims=True)
    ex = np.exp(np.maximum(lg - max_l, np.float32(-80.0))).astype(np.float32)
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

    clamped_d = np.minimum(nd, np.uint32(len(ds) - 1))
    node_scale = (ds[clamped_d] * bw).astype(np.float32)
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1 = np.where(cold_mask[None, :], cp[None, :] * node_scale[:, None], np.float32(0.0)).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            l_row = lg[b]
            p_row = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), l_row - rs[k] * p_row)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        has_cold = bool(np.any(picked & (~in_ram)))
        if has_cold:
            free_mask = in_ram | picked
            pen2 = np.where(free_mask[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    for b in range(nb):
        if norm_topk_prob:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(chosen[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(probs[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


class TreeBatchUnionRouter:
    """High-level Tree-Aware 2-Stage Batch-Union Router for burst & tree verification."""

    def __init__(
        self,
        anchor_scale: float = 0.85,
        depth_slope: float = 0.12,
        max_depth_scale: float = 2.25,
        confidence_beta: float = 0.35,
        rank_scales: Optional[Tuple[float, ...]] = None,
        batch_union: bool = True,
        max_depth: int = 16,
    ) -> None:
        self.depth_scale = make_tree_depth_scale(
            max_depth=max_depth,
            anchor_scale=anchor_scale,
            depth_slope=depth_slope,
            max_scale=max_depth_scale,
        )
        self.confidence_beta = float(confidence_beta)
        self.rank_scales = rank_scales
        self.batch_union = bool(batch_union)

    def _rank_scale_vec(self, topk: int) -> np.ndarray:
        if self.rank_scales is None:
            return np.ones(topk, dtype=np.float32)
        if len(self.rank_scales) == topk:
            return np.array(self.rank_scales, dtype=np.float32)
        return np.array([float(self.rank_scales[0])] + [1.0] * (topk - 1), dtype=np.float32)

    def route_tree_scores(
        self,
        scores: np.ndarray,
        bias: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        route_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route a verified draft tree (NB <= 16) for score+bias MoE routers."""
        nb = 1 if scores.ndim == 1 else int(scores.shape[0])
        nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
        bw = (
            np.ones(nb, dtype=np.float32)
            if path_probs is None
            else make_branch_confidence_scale(path_probs, confidence_beta=self.confidence_beta)
        )
        return route_tree_batch_union_numpy(
            scores=scores,
            bias=bias,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            node_depth=nd,
            depth_scale=self.depth_scale,
            branch_weight=bw,
            rank_scale=self._rank_scale_vec(topk),
            route_scale=route_scale,
            batch_union=self.batch_union,
        )

    def route_tree_softmax(
        self,
        logits: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        norm_topk_prob: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route a verified draft tree (NB <= 16) for logit-space softmax MoE routers."""
        nb = 1 if logits.ndim == 1 else int(logits.shape[0])
        nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
        bw = (
            np.ones(nb, dtype=np.float32)
            if path_probs is None
            else make_branch_confidence_scale(path_probs, confidence_beta=self.confidence_beta)
        )
        return route_softmax_tree_batch_union_numpy(
            logits=logits,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            node_depth=nd,
            depth_scale=self.depth_scale,
            branch_weight=bw,
            rank_scale=self._rank_scale_vec(topk),
            batch_union=self.batch_union,
            norm_topk_prob=norm_topk_prob,
        )
