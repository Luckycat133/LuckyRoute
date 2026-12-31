"""CPU research controls for forecast adjustment and per-layer quota training."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from luckyroute import eviction_forecast as fc
from luckyroute import layer_quota as quota
from luckyroute.interval_guard import IntervalGuard

SEED_TRANSITION = 84431
SEED_PRIOR = 84432
PRIOR_WEIGHT = 32.0
PAIR_PRIOR_WEIGHT = 64.0
DELTA_SCALE = 256.0
DELTA_CLIP = 64.0
PRIOR_SCALE = 256.0
PRIOR_CLIP = 64.0
MAX_SCORE = int(fc.SCALE)


def allocate(
    saved: np.ndarray,
    adverse: np.ndarray,
    budget: int,
    weight: int = 0,
) -> tuple[int, ...]:
    """Exact DP over integer quotas with deterministic tie-breaking."""
    if type(budget) is not int or budget < 0 or type(weight) is not int or weight < 0:
        raise ValueError("budget and weight must be nonnegative integers")
    s_arr = np.asarray(saved)
    a_arr = np.asarray(adverse)
    if s_arr.ndim != 2 or a_arr.shape != s_arr.shape:
        raise ValueError("expected matching 2D saved and adverse arrays")
    if s_arr.dtype.kind not in "iu" or a_arr.dtype.kind not in "iu":
        raise ValueError("saved and adverse must be integer arrays")
    if a_arr.size and int(a_arr.min()) < 0:
        raise ValueError("adverse must be nonnegative")
    n_layers, n_quota = s_arr.shape
    if n_layers == 0 or n_quota == 0:
        raise ValueError("saved and adverse must be non-empty")
    dp: dict[int, tuple[int, int, tuple[int, ...]]] = {0: (0, 0, ())}
    for l in range(n_layers):
        nxt: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        for spent, (obj0, neg_adv0, vec0) in dp.items():
            for q in range(n_quota):
                ns = spent + q
                if ns > budget:
                    continue
                sv = int(s_arr[l, q])
                av = int(a_arr[l, q])
                cand = (obj0 + sv - weight * av, neg_adv0 - av, vec0 + (-q,))
                cur = nxt.get(ns)
                if cur is None or cand > cur:
                    nxt[ns] = cand
        dp = nxt
    best_key, best_vec = None, ()
    for spent, (obj, neg_adv, vec) in dp.items():
        key = (obj, neg_adv, -spent, vec)
        if best_key is None or key > best_key:
            best_key, best_vec = key, vec
    return tuple(-x for x in best_vec)


def fit_adjustments(streams: Iterable[np.ndarray]) -> dict[str, np.ndarray]:
    """Fit transition, shuffled, prior, and shuffled_prior int16 controls."""
    stream_list: list[np.ndarray] = []
    for s in streams:
        arr = np.asarray(s)
        if arr.dtype != np.bool_:
            raise ValueError("streams must be boolean arrays")
        if arr.ndim != 3 or arr.size == 0:
            raise ValueError("expected non-empty [calls, L, E] demand tensors")
        stream_list.append(arr)
    if not stream_list:
        raise ValueError("streams must be non-empty")
    first = stream_list[0]
    _, n_layers, n_experts = first.shape
    exp_l = np.zeros((n_layers, n_experts), dtype=np.int64)
    ret_l = np.zeros((n_layers, n_experts), dtype=np.int64)
    pe = np.zeros((n_layers, n_experts, n_experts), dtype=np.int64)
    ps = np.zeros((n_layers, n_experts, n_experts), dtype=np.int64)
    for stream in stream_list:
        if stream.ndim != 3 or stream.shape[1:] != (n_layers, n_experts):
            raise ValueError("mismatched stream shape")
        future = fc.labels(stream)
        for l in range(n_layers):
            dem = stream[:, l, :].astype(np.int64)
            fut = future[:, l, :].astype(np.int64)
            not_curr = (dem == 0).astype(np.int64)
            elig_fut = ((fut == 1) & (dem == 0)).astype(np.int64)
            exp_l[l] += not_curr.sum(axis=0)
            ret_l[l] += elig_fut.sum(axis=0)
            pe[l] += dem.T @ not_curr
            ps[l] += dem.T @ elig_fut
    transition = np.zeros((n_layers, n_experts, n_experts), dtype=np.int16)
    prior = np.zeros((n_layers, n_experts), dtype=np.int16)
    for l in range(n_layers):
        p_base = (ret_l[l].astype(np.float64) + 1.0) / (exp_l[l].astype(np.float64) + PRIOR_WEIGHT)
        pe_l = pe[l].astype(np.float64)
        q_l = (ps[l].astype(np.float64) + PAIR_PRIOR_WEIGHT * p_base[None, :]) / (
            pe_l + PAIR_PRIOR_WEIGHT
        )
        raw_t = np.clip(DELTA_SCALE * (q_l - p_base[None, :]), -DELTA_CLIP, DELTA_CLIP)
        rec_t = np.rint(raw_t).astype(np.int16)
        rec_t[pe[l] == 0] = 0
        transition[l] = rec_t
        raw_p = np.clip(
            PRIOR_SCALE * (p_base - float(np.mean(p_base))), -PRIOR_CLIP, PRIOR_CLIP
        )
        prior[l] = np.rint(raw_p).astype(np.int16)
    rng_t = np.random.default_rng(SEED_TRANSITION)
    rng_p = np.random.default_rng(SEED_PRIOR)
    shuffled = np.empty_like(transition)
    shuffled_prior = np.empty_like(prior)
    for l in range(n_layers):
        shuffled[l] = transition[l, rng_t.permutation(n_experts), :]
        shuffled_prior[l] = prior[l, rng_p.permutation(n_experts)]
    return {
        "transition": transition,
        "shuffled": shuffled,
        "prior": prior,
        "shuffled_prior": shuffled_prior,
    }


def adjust(
    values: list[int],
    matrix: np.ndarray,
    layer: int,
    need: set[int] | frozenset[int] | list[int] | tuple[int, ...],
) -> list[int]:
    """Adjust base forecast values with transition [L,E,E] or prior [L,E]."""
    if not need:
        return [int(v) for v in values]
    arr = np.asarray(matrix)
    base = np.asarray(values, dtype=np.int64)
    if arr.ndim == 3:
        idx = sorted({int(u) for u in need})
        delta = np.rint(np.asarray(arr[layer, idx, :], dtype=np.float64).mean(axis=0))
    elif arr.ndim == 2:
        delta = np.rint(np.asarray(arr[layer], dtype=np.float64))
    else:
        raise ValueError("expected 2D prior or 3D transition matrix")
    return np.clip(base + delta.astype(np.int64), 0, MAX_SCORE).astype(np.int64).tolist()


def quota_curves(
    calls: Iterable[tuple[Any, Any, list[Any]]],
    config: dict[str, Any],
    blocks: np.ndarray,
    original: np.ndarray,
    limit: int = 16,
    premium: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer (saved, adverse) quota curves for one question."""
    if type(limit) is not int or limit < 0 or type(premium) is not int or premium < 0:
        raise ValueError("limit and premium must be nonnegative integers")
    caps = config["caps"]
    n_layers = len(caps)
    saved = np.zeros((n_layers, limit + 1), dtype=np.int64)
    adverse = np.zeros((n_layers, limit + 1), dtype=np.int64)
    call_list = list(calls)
    if not call_list:
        return saved, adverse
    if len(call_list[0][2]) != n_layers:
        raise ValueError("event count does not match layer count")
    init = [e.initial for e in call_list[0][2]]
    history = fc.History(blocks, config["hot"])
    guards = [
        [IntervalGuard([init[l]], [caps[l]], limit) for _ in range(limit + 1)]
        for l in range(n_layers)
    ]
    suffix = [[0] * (limit + 1) for _ in range(n_layers)]
    orig_arr = np.asarray(original, dtype=np.int64)
    for _, _, events in call_list:
        if len(events) != n_layers:
            raise ValueError("event count does not match layer count")
        scores = orig_arr[history.buckets()].tolist()
        seen = np.zeros_like(blocks, dtype=bool)
        for l, e in enumerate(events):
            need, victims = set(e.ids), set(e.victims)
            seen[l, list(need)] = True
            ref_m = int(e.counters[1])
            last_l, sc_l = history.last[l], scores[l]
            for q in range(1, limit + 1):
                g = guards[l][q]
                a, b = g.caches(0)
                prices = quota.restrict(a, b, need, victims, q, sc_l, last_l) if q < limit else sc_l
                step = g.visit(0, need, victims, values=prices, premium=premium)
                if int(step.reference_misses) != ref_m:
                    raise ValueError("reference mismatch")
                suffix_q = max(0, suffix[l][q] + int(step.misses) - ref_m)
                if suffix_q != int(step.excess):
                    raise ValueError("excess mismatch")
                after, target = g.caches(0)
                displaced = target - after
                if len(displaced) != int(step.displaced) or len(displaced) > q:
                    raise ValueError("displaced invariant violated")
                if suffix_q + int(step.displaced) > limit:
                    raise ValueError("suffix invariant violated")
                suffix[l][q] = suffix_q
                saved[l, q] += ref_m - int(step.misses)
                adverse[l, q] += len(need & (b - a))
        history.observe(seen)
    return saved, adverse
