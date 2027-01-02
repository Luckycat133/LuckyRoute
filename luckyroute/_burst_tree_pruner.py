"""Submodule of luckyroute.burst_spec."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

@dataclass
class DraftTreeNode:
    node_id: int; parent_id: int; depth: int; token_id: int; step_log_prob: float; cum_log_prob: float; predicted_cold_experts: Tuple[Tuple[int, int], ...] = ()

@dataclass(frozen=True)
class PrunedTreePlan:
    selected_node_ids: Tuple[int, ...]; token_ids: np.ndarray; parent_indices: np.ndarray; depths: np.ndarray; path_probs: np.ndarray
    tree_attention_mask: np.ndarray; committed_cold_union: int; unpruned_cold_union: int; free_ride_nodes: int; expected_accepted_tokens: float; marginal_ssd_mb: float

def predict_node_cold_experts_from_head2(pred_scores, slot_table, topk, cold_pen=None) -> List[Tuple[Tuple[int, int], ...]]:
    sc = np.asarray(pred_scores, np.float32); st = np.asarray(slot_table, np.int32)
    if sc.ndim != 3: raise ValueError(f"pred_scores must be [N_cand, L, E], got shape {sc.shape}")
    n_cand, n_layers, ne = sc.shape
    if st.shape != (n_layers, ne): raise ValueError(f"slot_table shape {st.shape} != {(n_layers, ne)}")
    is_cold = st < 0; eff = sc.copy()
    if cold_pen is not None:
        cp = np.asarray(cold_pen, np.float32)
        if cp.shape != (n_layers, ne): raise ValueError(f"cold_pen shape {cp.shape} != {(n_layers, ne)}")
        eff -= np.where(is_cold[None, :, :], cp[None, :, :], np.float32(0.0))
    top_idx = np.argpartition(-eff, kth=min(int(topk), ne) - 1, axis=-1)[:, :, :min(int(topk), ne)]
    n_idx, l_idx, k_idx = np.nonzero(np.take_along_axis(is_cold[None, :, :], top_idx, axis=-1))
    out: List[List[Tuple[int, int]]] = [[] for _ in range(n_cand)]
    for n, l, e in zip(n_idx.tolist(), l_idx.tolist(), top_idx[n_idx, l_idx, k_idx].tolist()): out[n].append((l, e))
    return [tuple(x) for x in out]

class CacheGuidedTreePruner:
    def __init__(self, lambda_io=0.08, mb_per_expert=18.8, max_nodes=16, max_cold_experts=None, min_path_prob=0.02):
        if not 1 <= max_nodes <= 16: raise ValueError(f"max_nodes must be in [1, 16] for 1-TG Metal kernel, got {max_nodes}")
        self.lambda_io, self.mb_per_expert, self.max_nodes = float(max(0.0, lambda_io)), float(max(0.0, mb_per_expert)), int(max_nodes)
        self.max_cold_experts = None if max_cold_experts is None else int(max(0, max_cold_experts)); self.min_path_prob = float(np.clip(min_path_prob, 0.0, 1.0))
    @classmethod
    def calibrated_for_hardware(cls, hw, max_nodes=16, aggressiveness=1.0, max_cold_experts=None):
        return cls(float(aggressiveness) * ((1000.0 / max(hw.ssd_bandwidth_gb_s * 1024.0, 1e-6)) / max(hw.gpu_base_ms, 1.0)) * 24.0, hw.mb_per_expert, max_nodes, max_cold_experts)
    def prune(self, candidates: Sequence[DraftTreeNode], max_nodes: Optional[int] = None) -> PrunedTreePlan:
        if not candidates: raise ValueError("candidates must contain at least the root anchor node")
        budget = self.max_nodes if max_nodes is None else int(np.clip(max_nodes, 1, 16))
        by_id = {n.node_id: n for n in candidates}; roots = [n for n in candidates if n.parent_id == -1 or n.depth == 0]
        if len(roots) != 1: raise ValueError(f"Expected exactly 1 root anchor node, found {len(roots)}")
        root = roots[0]; children: Dict[int, List[int]] = {n.node_id: [] for n in candidates}
        for n in candidates:
            if n.node_id != root.node_id:
                if n.parent_id not in by_id: raise ValueError(f"Node {n.node_id} references missing parent {n.parent_id}")
                children[n.parent_id].append(n.node_id)
        prob_sel, prob_front = [root.node_id], set(children[root.node_id])
        while len(prob_sel) < budget and prob_front:
            bp = max(prob_front, key=lambda nid: (by_id[nid].cum_log_prob, -nid)); prob_sel.append(bp); prob_front.remove(bp); prob_front.update(children[bp])
        unpruned_union: Set[Tuple[int, int]] = set()
        for nid in prob_sel: unpruned_union.update(by_id[nid].predicted_cold_experts)
        selected, committed, frontier, free_rides = [root.node_id], set(root.predicted_cold_experts), set(children[root.node_id]), 0
        min_log_p = math.log(max(self.min_path_prob, 1e-12))
        while len(selected) < budget and frontier:
            best_nid, best_score, best_new = None, -float("inf"), set()
            for nid in sorted(frontier):
                node = by_id[nid]
                if node.cum_log_prob < min_log_p: continue
                new_cold = set(node.predicted_cold_experts) - committed
                if self.max_cold_experts is not None and (len(committed) + len(new_cold)) > self.max_cold_experts: continue
                score = node.cum_log_prob - self.lambda_io * (float(len(new_cold)) * self.mb_per_expert)
                if score > best_score: best_score, best_nid, best_new = score, nid, new_cold
            if best_nid is None: break
            selected.append(best_nid); free_rides += int(len(best_new) == 0); committed.update(best_new); frontier.remove(best_nid); frontier.update(children[best_nid])
        nb = len(selected); old_to_new = {nid: i for i, nid in enumerate(selected)}
        parent_indices = np.array([-1 if by_id[nid].parent_id == -1 else old_to_new[by_id[nid].parent_id] for nid in selected], np.int32)
        path_probs = np.array([math.exp(min(0.0, by_id[nid].cum_log_prob)) for nid in selected], np.float32)
        mask = np.eye(nb, dtype=bool)
        for i in range(nb):
            cur = int(parent_indices[i])
            while cur != -1: mask[i, cur] = True; cur = int(parent_indices[cur])
        return PrunedTreePlan(tuple(selected), np.array([by_id[nid].token_id for nid in selected], np.int32), parent_indices, np.array([by_id[nid].depth for nid in selected], np.int32), path_probs, mask, len(committed), len(unpruned_union), free_rides, float(np.sum(path_probs)), float(len(committed)) * self.mb_per_expert)
