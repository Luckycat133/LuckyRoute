"""Submodule of luckyroute.burst_spec."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

class _SAMState:
    __slots__ = ("next", "link", "length", "last_pos", "positions")
    def __init__(self, length=0, link=-1, last_pos=-1):
        self.next, self.link, self.length, self.last_pos, self.positions = {}, link, length, last_pos, []

@dataclass(frozen=True)
class SAMDraftMatch:
    match_len: int; tokens: Tuple[int, ...]; step_alphas: Tuple[float, ...]; source_endpos: int; candidate_branches: Tuple[Tuple[int, ...], ...] = ()

class SuffixAutomatonDrafter:
    def __init__(self, min_match_len=3, max_positions_per_state=4, base_sam_alpha=0.94, alpha_decay=0.985):
        if min_match_len < 1: raise ValueError(f"min_match_len must be >= 1, got {min_match_len}")
        self.min_match_len, self.max_positions_per_state = int(min_match_len), int(max(1, max_positions_per_state))
        self.base_sam_alpha, self.alpha_decay = float(np.clip(base_sam_alpha, 0.0, 1.0)), float(np.clip(alpha_decay, 0.0, 1.0))
        self._states, self._last_state, self._tokens, self._query_state, self._query_len = [_SAMState()], 0, [], 0, 0
    @property
    def num_tokens(self) -> int: return len(self._tokens)
    @property
    def num_states(self) -> int: return len(self._states)
    def _record_pos(self, state_idx, pos):
        st = self._states[state_idx]; st.last_pos = pos
        if len(st.positions) >= self.max_positions_per_state: st.positions.pop(0)
        st.positions.append(pos)
    def extend_token(self, token):
        tok, pos = int(token), len(self._tokens); self._tokens.append(tok)
        cur = len(self._states); cur_st = _SAMState(self._states[self._last_state].length + 1, 0, pos); cur_st.positions.append(pos); self._states.append(cur_st)
        p = self._last_state
        while p != -1 and tok not in self._states[p].next: self._states[p].next[tok] = cur; p = self._states[p].link
        if p == -1: self._states[cur].link = 0
        else:
            q = self._states[p].next[tok]
            if self._states[p].length + 1 == self._states[q].length: self._states[cur].link = q
            else:
                clone = len(self._states); qs = self._states[q]; cs = _SAMState(self._states[p].length + 1, qs.link, qs.last_pos)
                cs.next, cs.positions = dict(qs.next), list(qs.positions); self._states.append(cs)
                while p != -1 and self._states[p].next.get(tok) == q: self._states[p].next[tok] = clone; p = self._states[p].link
                qs.link = self._states[cur].link = clone
        lp, hops = self._states[cur].link, 0
        while lp > 0 and hops < 4: self._record_pos(lp, pos); lp = self._states[lp].link; hops += 1
        self._last_state = cur
    def ingest(self, tokens): [self.extend_token(int(t)) for t in tokens]
    def step_query(self, token):
        tok, st, ml = int(token), self._query_state, self._query_len
        while st != -1 and tok not in self._states[st].next: st = self._states[st].link; ml = self._states[st].length if st != -1 else 0
        self._query_state, self._query_len = (0, 0) if st == -1 else (self._states[st].next[tok], ml + 1)
        return self._query_state, self._query_len
    def match_suffix(self, context_tail, max_draft=12, exclude_tail_len=0):
        empty = SAMDraftMatch(0, (), (), -1)
        if not context_tail or not self._tokens or max_draft <= 0: return empty
        st = ml = 0
        for tok in context_tail[-128:]:
            t = int(tok)
            while st != -1 and t not in self._states[st].next: st = self._states[st].link; ml = self._states[st].length if st != -1 else 0
            st, ml = (0, 0) if st == -1 else (self._states[st].next[t], ml + 1)
        max_end = len(self._tokens) - 1 - max(1, exclude_tail_len)
        best_s, best_l, valid = st, ml, []
        while best_s > 0 and best_l >= self.min_match_len:
            cand = [p for p in self._states[best_s].positions if 0 <= p <= max_end]
            if cand: valid = cand; break
            best_s = self._states[best_s].link; best_l = self._states[best_s].length if best_s > 0 else 0
        if not valid or best_l < self.min_match_len: return empty
        endpos = valid[-1]; avail = min(max_draft, len(self._tokens) - (endpos + 1))
        if avail <= 0: return empty
        draft = tuple(self._tokens[endpos + 1:endpos + 1 + avail])
        alpha0 = self.base_sam_alpha - 0.10 * (1.0 - min(1.0, (best_l - self.min_match_len + 1) / 6.0))
        alphas = tuple(float(np.clip(alpha0 * (self.alpha_decay ** i), 0.30, 0.985)) for i in range(avail))
        branches, seen = [draft], {draft}
        for pos in reversed(valid[:-1]):
            av = min(max_draft, len(self._tokens) - (pos + 1))
            if av > 0:
                seq = tuple(self._tokens[pos + 1:pos + 1 + av])
                if seq not in seen: seen.add(seq); branches.append(seq)
        return SAMDraftMatch(best_l, draft, alphas, endpos, tuple(branches))

def fuse_sam_and_mtp_alphas(sam_match, mtp_alphas, d_max):
    out = np.zeros(d_max, np.float64); n_mtp = len(mtp_alphas)
    for i in range(d_max):
        mtp_a = float(mtp_alphas[i]) if i < n_mtp else (float(mtp_alphas[-1]) * (0.85 ** (i - n_mtp + 1)) if n_mtp > 0 else 0.5)
        out[i] = max(float(sam_match.step_alphas[i]), mtp_a) if i < len(sam_match.step_alphas) else mtp_a
    return np.clip(out, 0.0, 0.995)
