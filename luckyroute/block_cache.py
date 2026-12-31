"""Count unit-cost loads on a fixed stream of atomic expert sets.

All requested weights must coexist for the block. No prefetch, bypass,
writeback, layering of caches or change of slot count. The initial layout is
given. These are simulated loads, not SSD reads or measured time.
"""
from __future__ import annotations

import numpy as np


def replay(demand: np.ndarray, initial: np.ndarray, *, decay: float = .96) -> dict[str, np.ndarray]:
    """Per-block, per-layer miss counts under three replacement rules.

    The offline rule evicts from the unpinned residents in decreasing
    next-use order. Exchange an earlier eviction of a nearer-use item with
    one of a farther-use item. Until the nearer use the two schedules can
    mirror each other with those two identities exchanged. At that use the
    modified schedule saves a miss, enough to reconcile on a later use.
    Simultaneous demands can require both, in which case the cost ties.
    Iterating on each victim yields the offline minimum for this contract.
    """
    if (not isinstance(demand, np.ndarray) or demand.dtype != np.bool_ or demand.ndim != 3
            or not all(demand.shape) or not isinstance(initial, np.ndarray)
            or initial.dtype != np.bool_ or initial.shape != demand.shape[1:]):
        raise ValueError("need bool [blocks, layers, experts] demand and [layers, experts] initial cache")
    if type(decay) not in (int, float) or not 0 < decay <= 1:
        raise ValueError("expected decay in (0,1]")
    blocks, layers, experts = demand.shape
    caps = initial.sum(axis=1)
    if np.any(caps == 0) or np.any(demand.sum(axis=2) > caps):
        raise ValueError("each layer must fit its entire block")
    # The next request at or after t equals the next request strictly after
    # t for every eviction candidate, since current demands are pinned.
    when = np.where(demand, np.arange(blocks)[:, None, None], blocks)
    next_use = np.minimum.accumulate(when[::-1], axis=0)[::-1]
    layer_ids = np.arange(layers)[:, None]
    slot = np.arange(experts)
    results = {}
    for rule in ("lru", "lfu", "offline"):
        cache = initial.copy()
        misses = np.empty((blocks, layers), dtype=np.int64)
        last = np.full(initial.shape, -1, dtype=np.int64)
        freq = initial.astype(np.float64)
        for t, need in enumerate(demand):
            missing = need & ~cache
            misses[t] = missing.sum(axis=1)
            # Stable sort breaks any remaining ties by smaller ID. In LFU
            # only resident hits have a surviving history after eviction.
            protected = ~cache | need
            if rule == "lfu":
                freq *= decay
                freq[missing] = 0.
                freq[need] += 1.
                order = np.lexsort((last, freq, protected), axis=-1)
            else:
                key = last if rule == "lru" else -next_use[t]
                order = np.argsort(np.where(protected, blocks+1, key), axis=1, kind="stable")
            evict = slot < misses[t, :, None]
            cache[layer_ids, order] &= ~evict
            cache |= need
            last[need] = t
        results[rule] = misses
    return results
