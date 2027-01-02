from __future__ import annotations
from dataclasses import dataclass
import random
import numpy as np
from .verification import _validate
from .verification_oracle import _exact_values
@dataclass(frozen=True)
class CoverResult:
    choices: np.ndarray
    cost: int
    weights: tuple[int, ...]
    updates: int
    fallbacks: int
    scale: int
    multiplier: int
def parameters(b, k):
    if type(b) is not int or type(k) is not int or min(b, k) < 1: raise ValueError('expected positive block width and selection count')
    size = b * k
    return (1 << (size - 1).bit_length(), 2 * (1 + (size * ((b + 1) * k + 1) - 1).bit_length()))
def _constraints(z, certain, remaining, k, floor):
    if len(certain) < k: yield (k - len(certain), (1,) * len(remaining))
    guaranteed = sorted((z[i] for i in certain), reverse=True)[:k]
    if len(guaranteed) == k and sum(guaranteed) >= floor: return
    thresholds = set(guaranteed)
    thresholds.update((z[i] for i in remaining))
    for c in sorted(thresholds, reverse=True):
        residual = floor - k * c - sum((max(v - c, 0) for v in guaranteed))
        if residual > 0: yield (residual, tuple((min(residual, max(z[i] - c, 0)) for i in remaining)))
def _certify(z, free, seen, weights, scale, multiplier, k, floor):
    steps = 0
    while True:
        certain = free + [i for i in seen if weights[i] >= scale]
        remaining = [i for i in seen if weights[i] < scale]
        for (residual, amounts) in _constraints(z, certain, remaining, k, floor):
            mass = sum((a * weights[i] for (i, a) in zip(remaining, amounts)))
            if mass < residual * multiplier * scale:
                if sum(amounts) < residual: raise AssertionError('proposal should be a feasible cover')
                for (i, a) in zip(remaining, amounts): weights[i] += (weights[i] * a + residual - 1) // residual
                steps += 1
                break
        else: return steps
def _select(z, free, offered, k, floor):
    rank = lambda i: (-z[i], i)
    free = sorted(free, key=rank)[:k]
    offered = sorted(offered, key=rank)[:k]
    for count in range(k - len(free), len(offered) + 1):
        ids = free[:k - count] + offered[:count]
        if sum((z[i] for i in ids)) >= floor: return sorted(ids, key=rank)
    return None
class _CoverState:
    def __init__(self, b, k, hot, seed, tickets=None):
        (self.scale, self.multiplier) = parameters(b, k)
        if tickets is None:
            if type(seed) is not int: raise ValueError('seed must be an integer')
            rng = random.Random(seed)
            self.tickets = [rng.randint(1, self.scale) for _ in hot]
        else:
            values = np.asarray(tickets)
            if values.shape != hot.shape or values.dtype.kind not in 'iu' or (values < 1).any() or (values > self.scale).any(): raise ValueError('expected one integer ticket in [1, scale] per expert')
            self.tickets = values.tolist()
        self.hot = hot
        self.weights = [0] * len(hot)
        (self.seen, self.paid) = ([], set())
        self.steps = self.failures = 0
    def step(self, z, proposal, free, floor):
        for i in proposal:
            if not self.hot[i] and (not self.weights[i]):
                self.weights[i] = 1
                self.seen.append(i)
        k = len(proposal)
        self.steps += _certify(z, free, self.seen, self.weights, self.scale, self.multiplier, k, floor)
        offered = [i for i in self.seen if i not in self.paid and self.tickets[i] <= self.weights[i]]
        ids = _select(z, free + list(self.paid), offered, k, floor)
        if ids is None:
            self.failures += 1
            ids = sorted(proposal, key=lambda i: (-z[i], i))
        self.paid.update((i for i in ids if not self.hot[i]))
        return ids
def cover_block(keys, first, resident, *, seed=0, tickets=None):
    (x, proposals, hot) = _validate(np.asarray(keys)[None], np.asarray(first)[None], resident)
    (b, k) = proposals.shape[1:]
    state = _CoverState(b, k, hot, seed, tickets)
    residents = np.flatnonzero(hot).tolist()
    choices = np.empty((b, k), dtype=np.intp)
    for (t, (row, proposal)) in enumerate(zip(x[0], proposals[0])):
        z = _exact_values(row)
        free = sorted(residents, key=lambda i: (-z[i], i))[:k]
        choices[t] = state.step(z, proposal.tolist(), free, sum((z[i] for i in proposal)))
    choices.setflags(write=False)
    return CoverResult(choices, len(state.paid), tuple(state.weights), state.steps, state.failures, state.scale, state.multiplier)
@dataclass(frozen=True)
class SurvivorResult:
    choices: np.ndarray
    cost: int
    first_pool: tuple[int, ...]
    switch: int | None
def _advance_pool(z, free, seen, k, floor, mandatory, pool):
    rank = lambda i: (-z[i], i)
    ordered = sorted(free + seen, key=rank)
    best = sum((z[i] for i in ordered[:k]))
    for i in ordered[:k]:
        if i not in free and (len(ordered) == k or best - z[i] + z[ordered[k]] < floor): mandatory.add(i)
    known = sorted(free + list(mandatory), key=rank)
    if len(known) >= k and sum((z[i] for i in known[:k])) >= floor: return pool
    if len(known) < k - 1: return set()
    deficit = floor - sum((z[i] for i in known[:k - 1]))
    candidates = {i for i in seen if i not in mandatory and z[i] >= deficit}
    return candidates if pool is None else pool & candidates
def survivor_block(keys, first, resident, *, seed=0, priority=None, fallback='minimum'):
    (x, proposals, hot) = _validate(np.asarray(keys)[None], np.asarray(first)[None], resident)
    if type(seed) is not int or fallback not in ('minimum', 'cover'): raise ValueError('expected an integer seed and minimum or cover fallback')
    (b, k) = proposals.shape[1:]
    if priority is None:
        order = list(range(len(hot)))
        random.Random(seed).shuffle(order)
    else:
        p = np.asarray(priority)
        if p.shape != hot.shape or p.dtype.kind not in 'iu' or (not np.array_equal(np.sort(p), np.arange(len(hot)))): raise ValueError('priority must be a permutation of the expert IDs')
        order = p.tolist()
    ranks = {i: j for (j, i) in enumerate(order)}
    residents = np.flatnonzero(hot).tolist()
    choices = np.empty((b, k), dtype=np.intp)
    (mandatory, seen, paid) = (set(), set(), set())
    (pool, initial, switch) = (None, (), None)
    shadow = _CoverState(b, k, hot, seed) if fallback == 'cover' else None
    for (t, (row, proposal)) in enumerate(zip(x[0], proposals[0])):
        z = _exact_values(row)
        floor = sum((z[i] for i in proposal))
        seen.update((i for i in proposal.tolist() if not hot[i]))
        free = sorted(residents, key=lambda i: (-z[i], i))[:k]
        if shadow is not None: shadow_ids = shadow.step(z, proposal.tolist(), free, floor)
        if switch is None:
            pool = _advance_pool(z, free, list(seen), k, floor, mandatory, pool)
            if pool is not None and (not pool): switch = t
            elif pool and (not initial): initial = tuple(sorted(pool))
        if switch is None:
            offered = mandatory - paid
            if pool: offered |= {min(pool, key=ranks.get)} - paid
        elif shadow is None: offered = seen - paid
        else: offered = {i for i in shadow_ids if not hot[i]} - paid
        ids = _select(z, free + list(paid), offered, k, floor)
        if ids is None: raise AssertionError('single-completion or fallback feasibility failed')
        choices[t] = ids
        paid.update((i for i in ids if not hot[i]))
        if not mandatory <= paid: raise AssertionError('a compulsory expert was omitted')
    choices.setflags(write=False)
    return SurvivorResult(choices, len(paid), initial, switch)
