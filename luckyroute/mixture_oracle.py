from __future__ import annotations
from functools import reduce
from operator import or_
import numpy as np
def _count(x): return bin(x).count('1')
_popcount = getattr(int, 'bit_count', _count)
def minimum_union(families):
    rows = []
    for masks in families:
        masks = tuple(masks)
        if not masks or any((type(m) is not int or m < 0 for m in masks)): raise ValueError('each row needs nonnegative integer masks')
        if 0 not in masks: rows.append(set(masks))
    suffix = [0] * (len(rows) + 1)
    for i in reversed(range(len(rows))): suffix[i] = suffix[i + 1] | reduce(or_, rows[i])
    dp = {0: 0}
    for (row, remaining) in zip(rows, suffix[1:]):
        nxt = {}
        for (active, paid) in dp.items():
            for keep in row:
                mask = (active | keep) & remaining
                value = paid + _popcount(keep & ~active)
                if mask not in nxt or nxt[mask] > value: nxt[mask] = value
        dp = nxt
    return dp[0]
def eligibility(exact, scores, hot, tau, *, spare_scores=None):
    (exact, scores, hot) = map(np.asarray, (exact, scores, hot))
    if exact.ndim != 2 or scores.ndim != 2 or len(scores) != len(exact) or (not 1 <= exact.shape[1] <= 6) or (hot.shape != (scores.shape[1],)) or (hot.dtype != np.bool_) or (exact.dtype.kind not in 'iu') or (exact < 0).any() or (exact >= hot.size).any() or (np.diff(np.sort(exact), axis=1) == 0).any() or (scores < 0).any() or (not np.isfinite(scores).all()) or (not 0 <= tau < 1):
        raise ValueError('invalid original sets, gate scores, resident mask or threshold')
    (n, k) = exact.shape
    codes = np.arange(1 << k)
    ranks = 1 << np.arange(k - 1, -1, -1)
    omitted = codes[:, None] & ranks != 0
    available = (~hot[exact] * ranks).sum(axis=1, keepdims=True)
    legal = codes & available == codes
    gate = np.take_along_axis(scores, exact, axis=-1).astype(np.float64)
    missing = np.zeros((n, 1 << k))
    overlap = np.zeros_like(missing)
    for j in range(k):
        missing[:, omitted[:, j]] += gate[:, j, None]
        overlap[:, ~omitted[:, j]] += gate[:, j, None]
    total = gate.sum(axis=1, keepdims=True)
    legal &= (missing <= tau * total) & ((total > 0.0) | (codes == 0))
    if spare_scores is not None:
        spare = np.asarray(spare_scores, dtype=np.float64)
        if spare.shape != exact.shape or (spare < 0).any() or (not np.isfinite(spare).all()): raise ValueError('expected one nonnegative spare list per row')
        prefix = np.concatenate([np.zeros((n, 1)), np.cumsum(spare, axis=1)], axis=1)
        extra = prefix[:, omitted.sum(axis=1)]
        legal &= (1.0 - tau) * extra <= tau * overlap
    return np.sum(legal.astype(np.uint64) << codes.astype(np.uint64), axis=1, dtype=np.uint64)
def _maximal_codes(word, k):
    if not word & 1 or word >> (1 << k): raise ValueError('expected a feasible zero omission and no out-of-range bits')
    while word:
        code = word.bit_length() - 1
        yield code
        sub = code
        while sub:
            word &= ~(1 << sub)
            sub = sub - 1 & code
        word &= ~1
def choices(ranks, word):
    k = len(ranks)
    total = reduce(or_, ranks)
    out = []
    for code in _maximal_codes(int(word), k):
        keep = total
        d = code
        while d:
            low = d & -d
            expert = ranks[k - low.bit_length()]
            if not expert: raise ValueError('resident cannot be omitted')
            keep ^= expert
            d -= low
        out.append((keep, code))
    return out
def gate_choices(exact, scores, hot, tau, *, spare_scores=None):
    words = eligibility(exact, scores, hot, tau, spare_scores=spare_scores)
    ids = [0 if present else 1 << e for (e, present) in enumerate(hot)]
    return [[mask for (mask, _) in choices([ids[e] for e in row], word)] for (row, word) in zip(exact, words)]
def greedy_subset(ranks, options, paid, *, priority=None):
    k = len(ranks)
    if priority is not None and len(priority) != k: raise ValueError('expected one priority per original rank')
    unpaid = sum((1 << j for (j, m) in enumerate(reversed(ranks)) if m and (not m & paid)))
    def order(option):
        (mask, code) = option
        drop = code & unpaid
        cost = 0 if priority is None else sum((w for (j, w) in enumerate(reversed(priority)) if drop & 1 << j))
        return (_popcount(mask & ~paid), cost, drop)
    (_, _, omitted) = min(map(order, options))
    kept = reduce(or_, (m for (j, m) in enumerate(reversed(ranks)) if not omitted & 1 << j), 0)
    return (kept, omitted)
