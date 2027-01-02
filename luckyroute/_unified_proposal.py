from __future__ import annotations
import math
from typing import List, Optional, Sequence
import numpy as np
from luckyroute._burst_controller import BurstDecision
from luckyroute._unified_engine import DraftProposal
from luckyroute.burst_spec import DraftTreeNode, SAMDraftMatch, predict_node_cold_experts_from_head2

class _UnifiedEngineProposalMixin:
    def _build_linear_proposal(self, draft_tokens: Sequence[int], step_alphas: Sequence[float], root_token: int,
            proposal_mode: str, sam_match: Optional[SAMDraftMatch] = None, burst_decision: Optional[BurstDecision] = None) -> DraftProposal:
        d, nb = len(draft_tokens), 1 + len(draft_tokens)
        probs = np.ones(nb, dtype=np.float32)
        prod = 1.0
        for i in range(d):
            prod *= float(np.clip(float(step_alphas[i]) if i < len(step_alphas) else 0.70, 0.0, 1.0))
            probs[i + 1] = np.float32(prod)
        return DraftProposal(
            draft_len=d, verify_nodes=nb, proposal_mode=proposal_mode,
            token_ids=np.array([int(root_token)] + [int(t) for t in draft_tokens], dtype=np.int32),
            parent_indices=np.array([-1] + list(range(d)), dtype=np.int32), depths=np.arange(nb, dtype=np.int32),
            path_probs=probs, tree_attention_mask=np.tril(np.ones((nb, nb), dtype=bool)),
            expected_accepted=float(np.sum(probs)), sam_match=sam_match, burst_decision=burst_decision, pruned_tree=None,
        )

    def propose_draft_tree(self, context_tail: Sequence[int], mtp_step_alphas: Optional[Sequence[float]] = None,
            mtp_draft_tokens: Optional[Sequence[int]] = None, candidate_nodes: Optional[Sequence[DraftTreeNode]] = None,
            head2_pred_scores: Optional[np.ndarray] = None, hit_rate_override: Optional[float] = None,
            apply_hysteresis: bool = True) -> DraftProposal:
        root_tok = int(context_tail[-1]) if context_tail else 0
        native_d = int(np.clip(self.hw_profile.native_mtp_depth, 1, max(1, self.cfg.tree_max_nodes - 1)))
        if not self.enabled or not self._burst_active:
            d = min(native_d, len(mtp_draft_tokens)) if mtp_draft_tokens is not None else native_d
            toks = list(mtp_draft_tokens[:d]) if mtp_draft_tokens is not None else [root_tok + i + 1 for i in range(d)]
            fallback = 0.75 if not self.enabled else self.burst_controller.ema_alpha
            alphas = list(mtp_step_alphas[:d]) if mtp_step_alphas is not None else [fallback] * d
            prop = self._build_linear_proposal(toks, alphas, root_tok, 'exact_identity' if not self.enabled else 'linear_mtp')
            self._last_proposal = prop
            return prop
        sam_match = None
        if self.cfg.use_sam_drafter and context_tail:
            m = self.sam_drafter.match_suffix(context_tail=context_tail, max_draft=self.burst_controller.cfg.d_max, exclude_tail_len=1)
            if m.match_len > 0 and len(m.tokens) > 0:
                self._sam_triggers += 1
                sam_match = m
        hr = self.burst_controller.ema_hit_rate if hit_rate_override is None else float(hit_rate_override)
        decision = self.burst_controller.select_draft_length(
            step_alphas=mtp_step_alphas, hit_rate=hr, sam_match=sam_match, apply_hysteresis=apply_hysteresis and (self.step_count > 0),
        )
        node_budget = int(np.clip(decision.verify_nodes, 1, self.cfg.tree_max_nodes))
        nodes_to_prune = None
        if self.cfg.use_tree_pruning and candidate_nodes:
            nodes_to_prune = list(candidate_nodes)
            if head2_pred_scores is not None:
                slot_mat = np.stack([self.clique_cache.get_slot_table(l) for l in range(self.n_layers)], axis=0)
                cold_pen_mat = np.stack([self.get_cold_penalty_vector(l, slot_mat[l]) for l in range(self.n_layers)], axis=0)
                cold_lists = predict_node_cold_experts_from_head2(head2_pred_scores, slot_mat, self.topk, cold_pen_mat)
                nodes_to_prune = [
                    node if (node.predicted_cold_experts or idx >= len(cold_lists)) else DraftTreeNode(
                        node.node_id, node.parent_id, node.depth, node.token_id, node.step_log_prob, node.cum_log_prob, cold_lists[idx]
                    )
                    for idx, node in enumerate(nodes_to_prune)
                ]
        elif self.cfg.use_tree_pruning and sam_match is not None and len(sam_match.candidate_branches) > 1 and node_budget >= 3:
            nodes_to_prune = [DraftTreeNode(0, -1, 0, root_tok, 0.0, 0.0)]
            nid = 1
            for b_idx, branch in enumerate(sam_match.candidate_branches[:3]):
                parent, cum_lp, prior = 0, 0.0, (1.0 if b_idx == 0 else (0.55 if b_idx == 1 else 0.35))
                for step_i, tok in enumerate(branch[: decision.draft_len]):
                    a = (sam_match.step_alphas[step_i] if step_i < len(sam_match.step_alphas) else 0.70) * (prior if step_i == 0 else 1.0)
                    cum_lp += (lp := math.log(max(min(a, 0.995), 1e-4)))
                    nodes_to_prune.append(DraftTreeNode(nid, parent, step_i + 1, int(tok), lp, cum_lp))
                    parent = nid; nid += 1
        if nodes_to_prune is not None:
            plan = self.tree_pruner.prune(nodes_to_prune, max_nodes=node_budget)
            prop = DraftProposal(
                draft_len=max(0, len(plan.selected_node_ids) - 1), verify_nodes=len(plan.selected_node_ids),
                proposal_mode='pruned_tree', token_ids=plan.token_ids, parent_indices=plan.parent_indices,
                depths=plan.depths, path_probs=plan.path_probs, tree_attention_mask=plan.tree_attention_mask,
                expected_accepted=plan.expected_accepted_tokens, sam_match=sam_match, burst_decision=decision, pruned_tree=plan,
            )
            self._last_proposal = prop
            return prop
        d, sam_len = decision.draft_len, (len(sam_match.tokens) if sam_match is not None else 0)
        draft_toks, draft_alphas = [], []
        for i in range(d):
            if i < sam_len and sam_match is not None:
                draft_toks.append(int(sam_match.tokens[i])); draft_alphas.append(float(sam_match.step_alphas[i]))
            elif mtp_draft_tokens is not None and i < len(mtp_draft_tokens):
                draft_toks.append(int(mtp_draft_tokens[i]))
                draft_alphas.append(float(mtp_step_alphas[i]) if (mtp_step_alphas is not None and i < len(mtp_step_alphas)) else self.burst_controller.ema_alpha)
            else:
                draft_toks.append(root_tok + i + 1)
                draft_alphas.append(float(mtp_step_alphas[i]) if (mtp_step_alphas is not None and i < len(mtp_step_alphas)) else float(self.burst_controller.ema_alpha * (0.98 ** i)))
        prop = self._build_linear_proposal(draft_toks, draft_alphas, root_tok, decision.mode, sam_match, decision)
        self._last_proposal = prop
        return prop
