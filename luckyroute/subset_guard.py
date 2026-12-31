"""Experimental causal selection over the original expert subsets, k <= 6.

Vectorized NumPy / MLX research path, separate from the fused serving code.
The history counts original IDs in this policy's own forward pass, regardless
of which choices it actually kept. No observations cross a block boundary.
"""
from __future__ import annotations

import numpy as np

from . import mass_guard as mg


def select_subset(keys, scores, resident, k, threshold, width, *, frequency=True, xp=np):
    """Minimize new loads with a highest-key resident fill and local TV cap.

    On ties, first maximize the sum of past occurrences of retained original
    experts (optional), then prefer earlier ranks in the current original set.
    The row-wise problem has at most 64 possible dropped subsets.
    """
    if (type(k) is not int or not 1 <= k <= 6 or type(width) is not int or not 1 <= width <= 16
            or keys.ndim != 2 or keys.shape[0] % width or type(frequency) is not bool
            or not 0 <= threshold < 1):
        raise ValueError("expected complete blocks, width 1..16, k 1..6 and a TV threshold")
    curve = mg.frontier(keys, scores, resident, k, xp=xp)
    n, experts = keys.shape
    exact = curve.exact
    bits = xp.array([1 << j for j in reversed(range(k))], dtype=xp.int32)
    codes = xp.arange(1 << k, dtype=xp.int32)
    omit = (codes[:, None] & bits) != 0
    count = xp.sum(omit.astype(xp.int32), axis=1)
    allowed = xp.sum((~resident[exact]).astype(xp.int32) * bits, axis=-1, keepdims=True)
    valid = (codes & allowed) == codes
    gate = xp.take_along_axis(scores, exact, -1)
    total = xp.sum(gate, axis=1, keepdims=True)
    common = xp.sum(gate[:, None, :] * (~omit)[None, :, :], axis=-1)
    # Highest-key residents already include each of the k-c original hot IDs.
    hot_mass = xp.take_along_axis(scores, curve.hot, -1)
    prefix = xp.concatenate([xp.zeros_like(hot_mass[:, :1]), xp.cumsum(hot_mass, axis=1)], axis=1)
    already = k - curve.count.astype(xp.int32)
    need = already + count[None, :]
    valid = valid & (need <= xp.sum(resident))
    added = (xp.take_along_axis(prefix, xp.minimum(k, need), axis=1)
             - xp.take_along_axis(prefix, already, axis=1))
    denom = xp.maximum(total, common + added)
    tv = 1 - common / xp.where(denom > 0, denom, 1.)
    feasible = (codes == 0) | (valid & (total > 0) & (tv <= threshold))

    # One more omission beats any possible past count or rank tie-break.
    benefit = count * (width * k + 1)
    if frequency:
        hits = mg.membership(exact, experts, xp=xp).astype(xp.int32).reshape(-1, width, experts)
        before = (xp.cumsum(hits, axis=1) - hits).reshape(n, experts)
        seen = xp.take_along_axis(before, exact, -1)
        benefit = benefit - xp.sum(seen[:, None, :] * omit[None, :, :].astype(xp.int32), axis=-1)
    priority = (benefit * (1 << k) - codes).astype(xp.int32)
    rewards = xp.where(feasible, priority, -1)
    paid = xp.zeros((n // width, experts), dtype=xp.bool_)
    rows = []
    for t in range(width):
        x = exact[t::width]
        protected = xp.take_along_axis(paid, x, -1)
        fixed = xp.sum(protected.astype(xp.int32) * bits, axis=-1, keepdims=True)
        allowed_now = (codes & fixed) == 0
        subset = xp.argmax(xp.where(allowed_now, rewards[t::width], -1), axis=1, keepdims=True)
        keep = (subset.astype(xp.int32) & bits) == 0
        retained = mg.membership(xp.where(keep, x, experts), experts + 1, xp=xp)[:, :-1]
        paid = paid | retained
        rows.append(resident | retained)
    eligible = xp.stack(rows, axis=1).reshape(n, experts)
    return mg._top(xp, xp.where(eligible, keys, -float("inf")), k)


def select_sorted(keys, scores, resident, k, threshold, width, *, frequency=False, xp=np):
    """Minimize new loads in the full subset family without enumerating subsets.

    Keep original residents and earlier paid originals. Refill with the highest
    key nonoriginal residents. At a fixed number of omissions, refill mass B
    is fixed. If the retained mass is A and the exact total is G, overlap is
    min(A/G, A/(A+B)), increasing in A. Thus dropping the lowest mixing scores
    gives the minimum TV at every count. Sorting applies only to the original
    k scores and can precede the sequential paid decisions.

    With frequency enabled, try one second order that protects recurring IDs.
    Use it only if it attains the same optimal count. This is not an optimality
    guarantee across rows, or for the frequency tie-break among all subsets.
    """
    if (type(width) is not int or not 1 <= width <= 16 or keys.ndim != 2
            or keys.shape[0] % width or type(frequency) is not bool or not 0 <= threshold < 1):
        raise ValueError("expected complete blocks, width 1..16 and a TV threshold")
    curve = mg.frontier(keys, scores, resident, k, xp=xp)
    n, experts = keys.shape
    exact = curve.exact
    gates = xp.take_along_axis(scores, exact, -1)
    total = xp.sum(gates, axis=1, keepdims=True)
    # Reverse rank before the stable sort to omit lower-key experts on ties.
    order = k - 1 - mg._top(xp, -gates[:, ::-1], k)
    ordered = xp.take_along_axis(exact, order, axis=1)
    priorities = [ordered]
    if frequency:
        hits = mg.membership(exact, experts, xp=xp).astype(xp.int32).reshape(-1, width, experts)
        before = (xp.cumsum(hits, axis=1) - hits).reshape(n, experts)
        counts = xp.take_along_axis(before, ordered, -1)
        # Explicit secondary rank also handles device sorts with unstable ties.
        by_freq = mg._top(xp, -(counts * k + xp.arange(k)), k)
        priorities.append(xp.take_along_axis(ordered, by_freq, axis=1))
    priority = xp.stack(priorities, axis=1)
    weights = xp.take_along_axis(scores[:, None, :], priority, axis=-1)
    hot_mass = xp.take_along_axis(scores, curve.hot, -1)
    prefix = xp.concatenate([xp.zeros_like(hot_mass[:, :1]), xp.cumsum(hot_mass, axis=1)], axis=1)
    already = k - curve.count.astype(xp.int32)
    exact_hot = xp.take_along_axis(prefix, already, axis=1)
    hot_total = xp.sum(resident)

    paid = xp.zeros((n // width, experts), dtype=xp.bool_)
    rows = []
    for t in range(width):
        s = slice(t, n, width)
        ids = priority[s]
        can_drop = ~(resident[ids] | xp.take_along_axis(paid[:, None, :], ids, axis=-1))
        dropped = xp.cumsum(can_drop.astype(xp.int32), axis=-1)
        overlap = total[s, None] - xp.cumsum(weights[s] * can_drop, axis=-1)
        need = dropped + already[s, None]
        extra = xp.take_along_axis(prefix[s, None, :], need, axis=-1) - exact_hot[s, None]
        denom = xp.maximum(total[s, None], overlap + extra)
        tv = 1. - overlap / xp.where(denom > 0., denom, 1.)
        valid = (need <= hot_total) & (total[s, None] > 0) & (tv <= threshold)
        best = xp.max(xp.where(valid, dropped, 0), axis=-1, keepdims=True)
        omit = can_drop & (dropped <= best)
        left = xp.where(omit, experts, ids)
        choice = left[:, 0]
        if frequency:
            choice = xp.where(best[:, 1] == best[:, 0], left[:, 1], choice)
        retained = mg.membership(choice, experts + 1, xp=xp)[:, :-1]
        paid = paid | retained
        rows.append(resident | retained)
    eligible = xp.stack(rows, axis=1).reshape(n, experts)
    return mg._top(xp, xp.where(eligible, keys, -float("inf")), k)
