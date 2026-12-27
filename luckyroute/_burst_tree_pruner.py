"""Submodule of luckyroute.burst_spec."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass
class DraftTreeNode:
    """Single candidate node in a speculative draft tree (EAGLE/Medusa/MTP/SAM)."""

    node_id: int
    parent_id: int  # -1 for root anchor node
    depth: int  # 0 for root anchor
    token_id: int
    step_log_prob: float  # log p(token | parent path); 0.0 for root
    cum_log_prob: float  # sum of step_log_probs from root (<= 0.0)
    predicted_cold_experts: Tuple[Tuple[int, int], ...] = ()  # ((layer_id, expert_id), ...)


@dataclass(frozen=True)
class PrunedTreePlan:
    """Executable verify plan produced by `CacheGuidedTreePruner` (NB <= 16)."""

    selected_node_ids: Tuple[int, ...]
    token_ids: np.ndarray  # [NB] int32
    parent_indices: np.ndarray  # [NB] int32 (remapped into 0..NB-1; -1 for root)
    depths: np.ndarray  # [NB] int32 (depths[0] == 0)
    path_probs: np.ndarray  # [NB] float32 (exp(cum_log_prob))
    tree_attention_mask: np.ndarray  # [NB, NB] bool (mask[i, j] == True iff j is ancestor of i or j == i)
    committed_cold_union: int  # Total distinct (layer, expert) cold misses across selected tree
    unpruned_cold_union: int  # Total distinct cold misses if top-NB by probability alone were taken
    free_ride_nodes: int  # Number of selected non-root nodes incurring 0 marginal SSD misses
    expected_accepted_tokens: float  # sum_{u in T} p(path(u)) (exact expectation for independent branches)
    marginal_ssd_mb: float


def predict_node_cold_experts_from_head2(
    pred_scores: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    cold_pen: Optional[np.ndarray] = None,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Convert Head-2 predicted effective scores `[N_cand, L, E]` into per-node cold sets.

    Conditions on Head 1's `cold_pen [L, E]` when provided so Head 2 ignores
    low-margin cold misses that Head 1 will reroute to resident experts.
    """
    sc = np.asarray(pred_scores, dtype=np.float32)
    st = np.asarray(slot_table, dtype=np.int32)
    if sc.ndim != 3:
        raise ValueError(f"pred_scores must be [N_cand, L, E], got shape {sc.shape}")
    n_cand, n_layers, ne = sc.shape
    if st.shape != (n_layers, ne):
        raise ValueError(f"slot_table shape {st.shape} != {(n_layers, ne)}")

    eff = sc.copy()
    is_cold = st < 0  # [L, E]
    if cold_pen is not None:
        cp = np.asarray(cold_pen, dtype=np.float32)
        if cp.shape != (n_layers, ne):
            raise ValueError(f"cold_pen shape {cp.shape} != {(n_layers, ne)}")
        eff -= np.where(is_cold[None, :, :], cp[None, :, :], np.float32(0.0))

    # Top-k per (candidate, layer)
    k = min(int(topk), ne)
    top_idx = np.argpartition(-eff, kth=k - 1, axis=-1)[:, :, :k]  # [N_cand, L, k]

    out: List[Tuple[Tuple[int, int], ...]] = []
    for n in range(n_cand):
        cold_pairs: List[Tuple[int, int]] = []
        for lid in range(n_layers):
            for e in top_idx[n, lid]:
                ei = int(e)
                if is_cold[lid, ei]:
                    cold_pairs.append((lid, ei))
        out.append(tuple(cold_pairs))
    return out


class CacheGuidedTreePruner:
    """Cache-Aware Draft Tree Pruner using Head-2 marginal SSD miss cost.

    Iteratively grows a connected subtree T (rooted at anchor node 0, |T| <= max_nodes)
    by maximizing:

        Score(u | T) = cum_log_prob(u) - lambda_io * Delta_C_ssd(u | T)

    where Delta_C_ssd(u | T) is the incremental SSD I/O cost (in MB, or count *
    mb_per_expert) of cold experts predicted for node u that are NOT already in
    the committed batch-union C_union(T).
    """

    def __init__(
        self,
        lambda_io: float = 0.08,
        mb_per_expert: float = 18.8,
        max_nodes: int = 16,
        max_cold_experts: Optional[int] = None,
        min_path_prob: float = 0.02,
    ) -> None:
        if max_nodes < 1 or max_nodes > 16:
            raise ValueError(f"max_nodes must be in [1, 16] for 1-TG Metal kernel, got {max_nodes}")
        self.lambda_io = float(max(0.0, lambda_io))
        self.mb_per_expert = float(max(0.0, mb_per_expert))
        self.max_nodes = int(max_nodes)
        self.max_cold_experts = None if max_cold_experts is None else int(max(0, max_cold_experts))
        self.min_path_prob = float(np.clip(min_path_prob, 0.0, 1.0))

    @classmethod
    def calibrated_for_hardware(
        cls,
        hw: MoEHardwareProfile,
        max_nodes: int = 16,
        aggressiveness: float = 1.0,
        max_cold_experts: Optional[int] = None,
    ) -> "CacheGuidedTreePruner":
        """Derive lambda_io directly from hardware SSD-to-GPU latency ratio.

        One extra cold expert costs `t_e = mb_per_expert / (ssd_bw * 1024) * 1000` ms.
        Setting lambda_io proportional to `t_e / gpu_base_ms` automatically scales
        pruning pressure across 1.77 MB/E (Qwen4) vs. 18.8 MB/E (DeepSeek-V4.1).
        """
        ms_per_cold_mb = 1000.0 / max(hw.ssd_bandwidth_gb_s * 1024.0, 1e-6)
        # Convert MB to fractional GPU-window penalty (calibrated in log-prob units)
        lambda_io = float(aggressiveness) * (ms_per_cold_mb / max(hw.gpu_base_ms, 1.0)) * 24.0
        return cls(
            lambda_io=lambda_io,
            mb_per_expert=hw.mb_per_expert,
            max_nodes=max_nodes,
            max_cold_experts=max_cold_experts,
        )

    def prune(
        self,
        candidates: Sequence[DraftTreeNode],
        max_nodes: Optional[int] = None,
    ) -> PrunedTreePlan:
        """Select a cache-optimal connected draft tree rooted at anchor node 0."""
        if not candidates:
            raise ValueError("candidates must contain at least the root anchor node")
        budget = self.max_nodes if max_nodes is None else int(np.clip(max_nodes, 1, 16))

        by_id: Dict[int, DraftTreeNode] = {n.node_id: n for n in candidates}
        roots = [n for n in candidates if n.parent_id == -1 or n.depth == 0]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly 1 root anchor node, found {len(roots)}")
        root = roots[0]

        # Build adjacency children map
        children: Dict[int, List[int]] = {n.node_id: [] for n in candidates}
        for n in candidates:
            if n.node_id != root.node_id:
                if n.parent_id not in by_id:
                    raise ValueError(f"Node {n.node_id} references missing parent {n.parent_id}")
                children[n.parent_id].append(n.node_id)

        # Compute unpruned probability-only baseline tree of the same size for exact SSD comparison
        prob_selected: List[int] = [root.node_id]
        prob_frontier: Set[int] = set(children[root.node_id])
        while len(prob_selected) < budget and prob_frontier:
            best_pid = max(prob_frontier, key=lambda nid: (by_id[nid].cum_log_prob, -nid))
            prob_selected.append(best_pid)
            prob_frontier.remove(best_pid)
            prob_frontier.update(children[best_pid])
        unpruned_union: Set[Tuple[int, int]] = set()
        for nid in prob_selected:
            unpruned_union.update(by_id[nid].predicted_cold_experts)

        # Greedy connected marginal-I/O tree growth
        selected: List[int] = [root.node_id]
        committed_cold: Set[Tuple[int, int]] = set(root.predicted_cold_experts)
        frontier: Set[int] = set(children[root.node_id])
        free_ride_nodes = 0
        min_log_p = math.log(max(self.min_path_prob, 1e-12))

        while len(selected) < budget and frontier:
            best_nid: Optional[int] = None
            best_score = -float("inf")
            best_new_cold: Set[Tuple[int, int]] = set()

            for nid in sorted(frontier):
                node = by_id[nid]
                if node.cum_log_prob < min_log_p:
                    continue
                new_cold = set(node.predicted_cold_experts) - committed_cold
                if self.max_cold_experts is not None and (len(committed_cold) + len(new_cold)) > self.max_cold_experts:
                    continue
                marginal_ssd_mb = float(len(new_cold)) * self.mb_per_expert
                score = node.cum_log_prob - self.lambda_io * marginal_ssd_mb
                if score > best_score:
                    best_score = score
                    best_nid = nid
                    best_new_cold = new_cold

            if best_nid is None:
                break

            selected.append(best_nid)
            if len(best_new_cold) == 0:
                free_ride_nodes += 1
            committed_cold.update(best_new_cold)
            frontier.remove(best_nid)
            frontier.update(children[best_nid])

        # Remap indices into contiguous [0..NB-1] topological order (parent always < child)
        nb = len(selected)
        old_to_new = {nid: idx for idx, nid in enumerate(selected)}
        token_ids = np.array([by_id[nid].token_id for nid in selected], dtype=np.int32)
        depths = np.array([by_id[nid].depth for nid in selected], dtype=np.int32)
        parent_indices = np.array(
            [-1 if by_id[nid].parent_id == -1 else old_to_new[by_id[nid].parent_id] for nid in selected],
            dtype=np.int32,
        )
        path_probs = np.array([math.exp(min(0.0, by_id[nid].cum_log_prob)) for nid in selected], dtype=np.float32)

        # Build exact causal tree attention mask: mask[i, j] == True iff j is an ancestor of i (or i == j)
        mask = np.zeros((nb, nb), dtype=bool)
        for i in range(nb):
            cur = i
            while cur != -1:
                mask[i, cur] = True
                cur = int(parent_indices[cur])

        # Expected accepted tokens across a verification tree:
        # Root contributes 1 guaranteed token; each non-root node u contributes p(path(u))
        # (under mutually-exclusive sibling events, sum_u p(path(u)) == E[accepted length]).
        exp_acc = float(np.sum(path_probs))
        return PrunedTreePlan(
            selected_node_ids=tuple(selected),
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            path_probs=path_probs,
            tree_attention_mask=mask,
            committed_cold_union=len(committed_cold),
            unpruned_cold_union=len(unpruned_union),
            free_ride_nodes=free_ride_nodes,
            expected_accepted_tokens=exp_acc,
            marginal_ssd_mb=float(len(committed_cold)) * self.mb_per_expert,
        )
