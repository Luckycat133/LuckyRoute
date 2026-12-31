"""Replay actual and virtual slot assignments for epoch-based reuse.

The virtual cache sees first-pass demands. Its pins are accepted cold
proposals still eligible for recovery. The physical cache sees only final
demands, keeps all entries still in the virtual roster, and can retain
other entries when space permits. Neither cache reads future requests.
"""
from __future__ import annotations

import numpy as np


def calls(first, selected, hot, kept, width):
    """Build first-pass, protected and final masks for a sequence of calls.

    first and selected are sequences of [positions,layers,k] integer arrays
    including rejected work. An epoch ends after width *retained* inputs.
    Each current request can use a previously proposed cold original. Pin
    only the earlier accepted proposals of the still open epoch between calls.
    """
    if (type(width) is not int or width < 1 or len(first) != len(selected)
            or len(first) != len(kept) or not len(first) or hot.ndim != 2
            or hot.dtype != np.bool_ or not all(hot.shape)):
        raise ValueError("invalid sequence or roster")
    layers = np.arange(len(hot))[:, None]
    position = 0
    carry = np.zeros_like(hot)
    demands = np.zeros((3, len(first), *hot.shape), dtype=bool)
    for step, (raw, final, retain) in enumerate(zip(first, selected, kept)):
        if (raw.ndim != 3 or raw.shape != final.shape or raw.shape[1] != len(hot)
                or not raw.shape[-1] or type(retain) is not int
                or not 1 <= retain <= len(raw) <= width):
            raise ValueError("invalid layer shape or retained input count")
        original, protected, actual = demands[:, step]
        protected[:] = carry
        prefix = carry.copy()
        for i, (x, y) in enumerate(zip(raw, final)):
            for mask, ids in ((original, x), (actual, y)):
                if (ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= hot.shape[1]).any()
                        or not np.diff(np.sort(ids, axis=-1), axis=-1).all()):
                    raise ValueError("invalid or repeated expert ID")
                mask[layers, ids] = True
            if (position+i) % width == 0:
                prefix.fill(False)
            # All proposed cold IDs survive. Added IDs are cold and have
            # already been paid in this epoch. Hot slots can only disappear.
            same = x[:, :, None] == y[:, None, :]
            if (np.any(~hot[layers, x] & ~same.any(-1))
                    or np.any(~same.any(-2) & ~prefix[layers, y])):
                raise ValueError("recovery used an unavailable expert")
            prefix[layers, x] = ~hot[layers, x]
            if i+1 == retain:
                carry = prefix.copy()
        position += retain
        if position % width == 0:
            carry.fill(False)
    return tuple(demands)


def _repayments(previous, provisional, limit):
    """Process layers in order, sharing one quota across the model.

    Before repayments the cumulative debt at layer i equals the previous
    total plus a prefix sum of changes. Cumulative repayments are exactly
    the running maximum of its positive excess. No layer borrows from a
    later layer, even if the latter will release slots.
    """
    without = previous.sum()+np.cumsum(provisional-previous)
    cumulative = np.maximum.accumulate(np.maximum(without-limit, 0))
    return np.diff(cumulative, prepend=0)


def replay(initial, original, protected, actual, *, rule="lru", decay=.96, debt_limit=None):
    """Unmodified capacities. Return counters for each call and layer.

    Faults in the real cache can exceed virtual faults on a single call.
    On *each prefix*, real faults plus outstanding virtual-only entries
    cannot exceed virtual faults. A pin changes the virtual policy and
    the comparison does not apply to an unpinned baseline.

    A nonnegative debt_limit also bounds real minus virtual faults in
    EVERY contiguous interval of layer visits. To enforce it we sometimes
    buy additional first-pass faults now. These count in both topup and
    real. They do not count as uses for future eviction priorities.
    """
    if debt_limit is not None and (type(debt_limit) is not int or debt_limit < 0):
        raise ValueError("expected a nonnegative integer debt limit or None")
    if (original.ndim != 3 or not all(original.shape) or initial.shape != original.shape[1:]
            or original.shape != protected.shape or original.shape != actual.shape
            or any(a.dtype != np.bool_ for a in (initial, original, protected, actual))
            or rule not in ("lru", "lfu") or type(decay) not in (int, float) or not 0 < decay <= 1):
        raise ValueError("expected aligned boolean masks and a supported eviction rule")
    n, layers, experts = original.shape
    bounded = debt_limit is not None and debt_limit < initial.size
    capacity = initial.sum(1)
    if not capacity.all() or np.any((original | protected).sum(-1) > capacity):
        raise ValueError("insufficient slots for simultaneous demands and pins")
    if np.any(actual & ~(protected | original)):
        raise ValueError("recovered request outside the shadow roster")
    shadow, real = initial.copy(), initial.copy()
    last = np.full_like(initial, -1, dtype=np.int64)
    use = last.copy()
    freq = initial.astype(np.float64)
    row = np.arange(layers)[:, None]
    rank = np.arange(experts)
    counters = {k: np.empty((n, layers), dtype=np.int64)
                for k in ("shadow", "real", "owed", "topup", "extra_hits", "extra_ids", "pins")}
    balance = np.zeros(layers, dtype=np.int64)
    owed = np.zeros_like(balance)
    for t, (need, pin, demand) in enumerate(zip(original, protected, actual)):
        if np.any(pin & ~(shadow & real)):
            raise ValueError("an epoch pin is not resident in both caches")
        # Virtual metadata sees all first-pass uses, including dropped hot IDs.
        fault = need & ~shadow
        count = fault.sum(1)
        unavailable = ~shadow | need | pin
        if rule == "lfu":
            freq *= decay
            freq[fault] = 0.
            freq[need] += 1.
            order = np.lexsort((last, freq, unavailable), axis=1)
        else:
            order = np.argsort(np.where(unavailable, n+1, last), axis=1, kind="stable")
        shadow[row, order] &= ~(rank < count[:, None])
        shadow |= need
        last[need] = t

        # Keep all physically present members of the updated virtual roster.
        # Use LRU *only among the remaining slots* to admit actual misses.
        hits = (demand & ~need & real).sum(1)
        extra = (demand & ~need).sum(1)
        admit = demand
        topup = np.zeros_like(owed)
        if bounded:
            missing = shadow & ~(real | demand)
            topup = _repayments(owed, missing.sum(1), debt_limit)
            if np.any(topup):
                # Debt can increase only on a new virtual miss. Buy the
                # most recently used of these, breaking ties by expert ID.
                eligible = missing & fault
                if np.any(topup > eligible.sum(1)):
                    raise AssertionError("repayment exceeds new virtual faults")
                priority = np.argsort(np.where(eligible, -use, n+1), axis=1, kind="stable")
                admit = demand.copy()
                admit[row, priority] |= rank < topup[:, None]
        loads = (admit & ~real).sum(1)
        victims = np.argsort(np.where(real & ~shadow, use, n+1), axis=1, kind="stable")
        real[row, victims] &= ~(rank < loads[:, None])
        real |= admit
        use[demand] = t
        previous = owed
        owed = (shadow & ~real).sum(1)
        if bounded and np.any(previous.sum()+np.cumsum(owed-previous) > debt_limit):
            raise AssertionError("layer visit exceeded shared debt limit")
        balance += count-loads
        if (np.any(owed+loads > previous+count) or np.any(owed > balance)
                or np.any(hits != extra)
                or np.any(shadow.sum(1) != capacity) or np.any(real.sum(1) != capacity)
                or np.any((need | pin) & ~shadow) or np.any(demand & ~real)):
            raise AssertionError("cache invariant failed")
        for key, values in (("shadow", count), ("real", loads), ("owed", owed), ("topup", topup),
                            ("extra_hits", hits), ("extra_ids", extra), ("pins", pin.sum(1))):
            counters[key][t] = values
    return counters
