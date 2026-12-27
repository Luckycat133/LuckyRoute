from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute._burst_controller import BurstDecision
from luckyroute._unified_engine import DraftProposal
from luckyroute.burst_spec import CacheGuidedTreePruner, DraftTreeNode, PrunedTreePlan, SAMDraftMatch, SuffixAutomatonDrafter, make_branch_confidence_scale, make_tree_depth_scale, predict_node_cold_experts_from_head2

class _UnifiedEngineProposalMixin:
    def _build_linear_proposal(
        self,
        draft_tokens: Sequence[int],
        step_alphas: Sequence[float],
        root_token: int,
        proposal_mode: str,
        sam_match: Optional[SAMDraftMatch] = None,
        burst_decision: Optional[BurstDecision] = None,
    ) -> DraftProposal:
        d = len(draft_tokens)
        nb = 1 + d
        token_ids = np.array([int(root_token)] + [int(t) for t in draft_tokens], dtype=np.int32)
        parent_indices = np.array([-1] + list(range(d)), dtype=np.int32)
        depths = np.arange(nb, dtype=np.int32)
        probs = np.ones(nb, dtype=np.float32)
        prod = 1.0
        for i in range(d):
            a_i = float(step_alphas[i]) if i < len(step_alphas) else 0.70
            prod *= float(np.clip(a_i, 0.0, 1.0))
            probs[i + 1] = np.float32(prod)
        mask = np.tril(np.ones((nb, nb), dtype=bool))
        return DraftProposal(
            draft_len=d,
            verify_nodes=nb,
            proposal_mode=proposal_mode,
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            path_probs=probs,
            tree_attention_mask=mask,
            expected_accepted=float(np.sum(probs)),
            sam_match=sam_match,
            burst_decision=burst_decision,
            pruned_tree=None,
        )

    def propose_draft_tree(
        self,
        context_tail: Sequence[int],
        mtp_step_alphas: Optional[Sequence[float]] = None,
        mtp_draft_tokens: Optional[Sequence[int]] = None,
        candidate_nodes: Optional[Sequence[DraftTreeNode]] = None,
        head2_pred_scores: Optional[np.ndarray] = None,
        hit_rate_override: Optional[float] = None,
        apply_hysteresis: bool = True,
    ) -> DraftProposal:
        """Select optimal draft width or cache-pruned verification tree for the next step.

        Args:
            context_tail: Recent token IDs ending at the current anchor token.
            mtp_step_alphas: Per-step draft acceptance probabilities from MTP/EAGLE head.
            mtp_draft_tokens: Candidate draft token IDs from MTP/EAGLE head.
            candidate_nodes: Optional explicit draft tree candidates for ``CacheGuidedTreePruner``.
            head2_pred_scores: Optional ``[N_cand, L, E]`` Head-2 predicted scores used to
                populate ``predicted_cold_experts`` on ``candidate_nodes`` if empty.
            hit_rate_override: Optional override for current cache hit rate telemetry.
            apply_hysteresis: Whether to apply anti-chatter hysteresis in ``AdaptiveBurstController``.
        """
        root_tok = int(context_tail[-1]) if context_tail else 0
        native_d = int(np.clip(self.hw_profile.native_mtp_depth, 1, max(1, self.cfg.tree_max_nodes - 1)))

        if not self.enabled:
            d = min(native_d, len(mtp_draft_tokens)) if mtp_draft_tokens is not None else native_d
            toks = (
                list(mtp_draft_tokens[:d])
                if mtp_draft_tokens is not None
                else [root_tok + i + 1 for i in range(d)]
            )
            alphas = (
                list(mtp_step_alphas[:d])
                if mtp_step_alphas is not None
                else [0.75] * d
            )
            prop = self._build_linear_proposal(toks, alphas, root_tok, proposal_mode="exact_identity")
            self._last_proposal = prop
            return prop

        if not self._burst_active:
            d = min(native_d, len(mtp_draft_tokens)) if mtp_draft_tokens is not None else native_d
            toks = (
                list(mtp_draft_tokens[:d])
                if mtp_draft_tokens is not None
                else [root_tok + i + 1 for i in range(d)]
            )
            alphas = (
                list(mtp_step_alphas[:d])
                if mtp_step_alphas is not None
                else [self.burst_controller.ema_alpha] * d
            )
            prop = self._build_linear_proposal(toks, alphas, root_tok, proposal_mode="linear_mtp")
            self._last_proposal = prop
            return prop

        # Burst Co-Design Mode:
        # 1. Query O(1) Suffix Automaton for zero-compute verbatim burst matches
        sam_match: Optional[SAMDraftMatch] = None
        if self.cfg.use_sam_drafter and context_tail:
            sam_match = self.sam_drafter.match_suffix(
                context_tail=context_tail,
                max_draft=self.burst_controller.cfg.d_max,
                exclude_tail_len=1,
            )
            if sam_match.match_len > 0 and len(sam_match.tokens) > 0:
                self._sam_triggers += 1
            else:
                sam_match = None

        # 2. Closed-form Adaptive Burst Controller selects optimal draft length d
        hr = self.burst_controller.ema_hit_rate if hit_rate_override is None else float(hit_rate_override)
        decision = self.burst_controller.select_draft_length(
            step_alphas=mtp_step_alphas,
            hit_rate=hr,
            sam_match=sam_match,
            apply_hysteresis=apply_hysteresis and (self.step_count > 0),
        )
        node_budget = int(np.clip(decision.verify_nodes, 1, self.cfg.tree_max_nodes))

        # 3. Cache-Guided Tree Pruning (when candidate tree is supplied or SAM has multi-occurrence branches)
        nodes_to_prune: Optional[List[DraftTreeNode]] = None
        if self.cfg.use_tree_pruning and candidate_nodes is not None and len(candidate_nodes) > 0:
            nodes_to_prune = list(candidate_nodes)
            if head2_pred_scores is not None:
                slot_mat = np.stack([self.clique_cache.get_slot_table(l) for l in range(self.n_layers)], axis=0)  # noqa: E741
                cold_pen_mat = np.stack(
                    [self.get_cold_penalty_vector(l, slot_mat[l]) for l in range(self.n_layers)], axis=0  # noqa: E741
                )
                cold_lists = predict_node_cold_experts_from_head2(
                    pred_scores=head2_pred_scores,
                    slot_table=slot_mat,
                    topk=self.topk,
                    cold_pen=cold_pen_mat,
                )
                enriched: List[DraftTreeNode] = []
                for idx, node in enumerate(nodes_to_prune):
                    if not node.predicted_cold_experts and idx < len(cold_lists):
                        enriched.append(
                            DraftTreeNode(
                                node_id=node.node_id,
                                parent_id=node.parent_id,
                                depth=node.depth,
                                token_id=node.token_id,
                                step_log_prob=node.step_log_prob,
                                cum_log_prob=node.cum_log_prob,
                                predicted_cold_experts=cold_lists[idx],
                            )
                        )
                    else:
                        enriched.append(node)
                nodes_to_prune = enriched
        elif (
            self.cfg.use_tree_pruning
            and sam_match is not None
            and len(sam_match.candidate_branches) > 1
            and node_budget >= 3
        ):
            # Construct multi-branch candidate tree from SAM's distinct historical continuations
            nodes_to_prune = [
                DraftTreeNode(
                    node_id=0,
                    parent_id=-1,
                    depth=0,
                    token_id=root_tok,
                    step_log_prob=0.0,
                    cum_log_prob=0.0,
                )
            ]
            next_id = 1
            for b_idx, branch in enumerate(sam_match.candidate_branches[:3]):
                parent = 0
                cum_lp = 0.0
                branch_prior = 1.0 if b_idx == 0 else (0.55 if b_idx == 1 else 0.35)
                for step_i, tok in enumerate(branch[: decision.draft_len]):
                    a_step = (
                        sam_match.step_alphas[step_i]
                        if step_i < len(sam_match.step_alphas)
                        else 0.70
                    ) * (branch_prior if step_i == 0 else 1.0)
                    lp = math.log(max(min(a_step, 0.995), 1e-4))
                    cum_lp += lp
                    nodes_to_prune.append(
                        DraftTreeNode(
                            node_id=next_id,
                            parent_id=parent,
                            depth=step_i + 1,
                            token_id=int(tok),
                            step_log_prob=lp,
                            cum_log_prob=cum_lp,
                        )
                    )
                    parent = next_id
                    next_id += 1

        if nodes_to_prune is not None:
            plan = self.tree_pruner.prune(nodes_to_prune, max_nodes=node_budget)
            prop = DraftProposal(
                draft_len=max(0, int(len(plan.selected_node_ids)) - 1),
                verify_nodes=int(len(plan.selected_node_ids)),
                proposal_mode="pruned_tree",
                token_ids=plan.token_ids,
                parent_indices=plan.parent_indices,
                depths=plan.depths,
                path_probs=plan.path_probs,
                tree_attention_mask=plan.tree_attention_mask,
                expected_accepted=plan.expected_accepted_tokens,
                sam_match=sam_match,
                burst_decision=decision,
                pruned_tree=plan,
            )
            self._last_proposal = prop
            return prop

        # Linear adaptive burst proposal (combining SAM prefix + MTP tail)
        d = decision.draft_len
        draft_toks: List[int] = []
        draft_alphas: List[float] = []
        sam_len = len(sam_match.tokens) if sam_match is not None else 0
        for i in range(d):
            if i < sam_len and sam_match is not None:
                draft_toks.append(int(sam_match.tokens[i]))
                draft_alphas.append(float(sam_match.step_alphas[i]))
            elif mtp_draft_tokens is not None and i < len(mtp_draft_tokens):
                draft_toks.append(int(mtp_draft_tokens[i]))
                a_i = (
                    float(mtp_step_alphas[i])
                    if (mtp_step_alphas is not None and i < len(mtp_step_alphas))
                    else self.burst_controller.ema_alpha
                )
                draft_alphas.append(a_i)
            else:
                draft_toks.append(root_tok + i + 1)
                a_i = (
                    float(mtp_step_alphas[i])
                    if (mtp_step_alphas is not None and i < len(mtp_step_alphas))
                    else float(self.burst_controller.ema_alpha * (0.98 ** i))
                )
                draft_alphas.append(a_i)

        prop = self._build_linear_proposal(
            draft_toks,
            draft_alphas,
            root_tok,
            proposal_mode=decision.mode,
            sam_match=sam_match,
            burst_decision=decision,
        )
        self._last_proposal = prop
        return prop
