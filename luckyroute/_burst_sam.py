"""Submodule of luckyroute.burst_spec."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


class _SAMState:
    """Internal automaton state for online suffix automaton construction."""

    __slots__ = ("next", "link", "length", "last_pos", "positions")

    def __init__(self, length: int = 0, link: int = -1, last_pos: int = -1) -> None:
        self.next: Dict[int, int] = {}
        self.link: int = link
        self.length: int = length
        self.last_pos: int = last_pos
        self.positions: List[int] = []


@dataclass(frozen=True)
class SAMDraftMatch:
    """Result of querying a SuffixAutomatonDrafter for burst continuations."""

    match_len: int
    tokens: Tuple[int, ...]
    step_alphas: Tuple[float, ...]
    source_endpos: int
    candidate_branches: Tuple[Tuple[int, ...], ...] = ()


class SuffixAutomatonDrafter:
    """Online O(1)-amortized Suffix Automaton over token IDs.

    Maintains a dynamic suffix automaton over both a static context (prompt /
    repository prefix) and the live generated token stream. Supports:
      - O(1) amortized append per token.
      - O(1) amortized state tracking for exact longest suffix matching.
      - Burst linear continuation retrieval up to `max_draft` tokens.
      - Multi-occurrence branching continuation retrieval for tree drafting.
    """

    def __init__(
        self,
        min_match_len: int = 3,
        max_positions_per_state: int = 4,
        base_sam_alpha: float = 0.94,
        alpha_decay: float = 0.985,
    ) -> None:
        if min_match_len < 1:
            raise ValueError(f"min_match_len must be >= 1, got {min_match_len}")
        self.min_match_len = int(min_match_len)
        self.max_positions_per_state = int(max(1, max_positions_per_state))
        self.base_sam_alpha = float(np.clip(base_sam_alpha, 0.0, 1.0))
        self.alpha_decay = float(np.clip(alpha_decay, 0.0, 1.0))
        self._states: List[_SAMState] = [_SAMState(length=0, link=-1, last_pos=-1)]
        self._last_state: int = 0
        self._tokens: List[int] = []
        # Live query cursor state for O(1) streaming match tracking
        self._query_state: int = 0
        self._query_len: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self._tokens)

    @property
    def num_states(self) -> int:
        return len(self._states)

    def _record_pos(self, state_idx: int, pos: int) -> None:
        st = self._states[state_idx]
        st.last_pos = pos
        if len(st.positions) >= self.max_positions_per_state:
            st.positions.pop(0)
        st.positions.append(pos)

    def extend_token(self, token: int) -> None:
        """Append a single token to the suffix automaton in O(1) amortized time."""
        tok = int(token)
        pos = len(self._tokens)
        self._tokens.append(tok)

        cur = len(self._states)
        cur_state = _SAMState(length=self._states[self._last_state].length + 1, link=0, last_pos=pos)
        cur_state.positions.append(pos)
        self._states.append(cur_state)

        p = self._last_state
        while p != -1 and tok not in self._states[p].next:
            self._states[p].next[tok] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].next[tok]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                q_state = self._states[q]
                clone_state = _SAMState(
                    length=self._states[p].length + 1,
                    link=q_state.link,
                    last_pos=q_state.last_pos,
                )
                clone_state.next = dict(q_state.next)
                clone_state.positions = list(q_state.positions)
                self._states.append(clone_state)
                while p != -1 and self._states[p].next.get(tok) == q:
                    self._states[p].next[tok] = clone
                    p = self._states[p].link
                self._states[q].link = clone
                self._states[cur].link = clone

        # Propagate latest occurrence up short suffix-link chain (bounded by 4 hops for O(1) work)
        link_p = self._states[cur].link
        hops = 0
        while link_p > 0 and hops < 4:
            self._record_pos(link_p, pos)
            link_p = self._states[link_p].link
            hops += 1

        self._last_state = cur

    def ingest(self, tokens: Sequence[int]) -> None:
        """Index a sequence of tokens (prompt, repository prefix, or generated chunk)."""
        for tok in tokens:
            self.extend_token(int(tok))

    def step_query(self, token: int) -> Tuple[int, int]:
        """Advance the streaming query cursor by one token in O(1) amortized time.

        Returns `(query_state, match_len)`.
        """
        tok = int(token)
        st = self._query_state
        ml = self._query_len
        while st != -1 and tok not in self._states[st].next:
            st = self._states[st].link
            ml = self._states[st].length if st != -1 else 0
        if st == -1:
            self._query_state = 0
            self._query_len = 0
        else:
            self._query_state = self._states[st].next[tok]
            self._query_len = ml + 1
        return self._query_state, self._query_len

    def match_suffix(
        self,
        context_tail: Sequence[int],
        max_draft: int = 12,
        exclude_tail_len: int = 0,
    ) -> SAMDraftMatch:
        """Find the longest suffix of `context_tail` in the automaton with a valid continuation.

        Args:
            context_tail: Recent token IDs ending at the current decode position.
            max_draft: Maximum continuation tokens to retrieve.
            exclude_tail_len: Exclude occurrences ending within the last
                `exclude_tail_len` indexed positions (prevents matching the
                just-appended current position itself).
        """
        if not context_tail or not self._tokens or max_draft <= 0:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        # Walk the automaton over context_tail (bounded to last 128 tokens for O(1) latency)
        window = context_tail[-128:]
        st = 0
        ml = 0
        for tok in window:
            t = int(tok)
            while st != -1 and t not in self._states[st].next:
                st = self._states[st].link
                ml = self._states[st].length if st != -1 else 0
            if st == -1:
                st = 0
                ml = 0
            else:
                st = self._states[st].next[t]
                ml += 1

        max_valid_endpos = len(self._tokens) - 1 - max(1, exclude_tail_len)
        # Walk suffix links until we find a state with an earlier occurrence having continuation tokens
        best_state = st
        best_len = ml
        valid_positions: List[int] = []
        while best_state > 0 and best_len >= self.min_match_len:
            cand_pos = [p for p in self._states[best_state].positions if 0 <= p <= max_valid_endpos]
            if cand_pos:
                valid_positions = cand_pos
                break
            best_state = self._states[best_state].link
            best_len = self._states[best_state].length if best_state > 0 else 0

        if not valid_positions or best_len < self.min_match_len:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        # Most recent valid occurrence gives highest temporal locality
        endpos = valid_positions[-1]
        avail = min(max_draft, len(self._tokens) - (endpos + 1))
        if avail <= 0:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        draft_toks = tuple(self._tokens[endpos + 1 : endpos + 1 + avail])

        # Calibrate step acceptance probabilities from match length:
        # longer exact matches indicate strong boilerplate / code-edit repetition
        len_boost = min(1.0, (best_len - self.min_match_len + 1) / 6.0)
        alpha0 = self.base_sam_alpha - 0.10 * (1.0 - len_boost)
        alphas = tuple(
            float(np.clip(alpha0 * (self.alpha_decay ** i), 0.30, 0.985))
            for i in range(avail)
        )

        # Collect distinct alternative continuation branches from earlier occurrences
        branches: List[Tuple[int, ...]] = [draft_toks]
        seen = {draft_toks}
        for pos in reversed(valid_positions[:-1]):
            av = min(max_draft, len(self._tokens) - (pos + 1))
            if av > 0:
                seq = tuple(self._tokens[pos + 1 : pos + 1 + av])
                if seq not in seen:
                    seen.add(seq)
                    branches.append(seq)

        return SAMDraftMatch(
            match_len=best_len,
            tokens=draft_toks,
            step_alphas=alphas,
            source_endpos=endpos,
            candidate_branches=tuple(branches),
        )


def fuse_sam_and_mtp_alphas(
    sam_match: SAMDraftMatch,
    mtp_alphas: Sequence[float],
    d_max: int,
) -> np.ndarray:
    """Fuse SAM retrieval acceptance confidence with native MTP/EAGLE confidence head.

    When SAM fires (`sam_match.match_len > 0`), its high-confidence tokens cover
    the matched prefix and seamlessly fall back to MTP/EAGLE head probabilities
    for any residual steps up to `d_max`.
    """
    out = np.zeros(d_max, dtype=np.float64)
    n_sam = min(len(sam_match.step_alphas), d_max)
    n_mtp = len(mtp_alphas)
    for i in range(d_max):
        mtp_a = float(mtp_alphas[i]) if i < n_mtp else (float(mtp_alphas[-1]) * (0.85 ** (i - n_mtp + 1)) if n_mtp > 0 else 0.5)
        if i < n_sam:
            out[i] = max(float(sam_match.step_alphas[i]), mtp_a)
        else:
            out[i] = mtp_a
    return np.clip(out, 0.0, 0.995)
