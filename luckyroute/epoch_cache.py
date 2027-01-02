from __future__ import annotations
import numpy as np
def calls(first, selected, hot, kept, width):
    if type(width) is not int or width < 1 or len(first) != len(selected) or len(first) != len(kept) or not len(first) or hot.ndim != 2 or hot.dtype != np.bool_ or not all(hot.shape): raise ValueError('invalid sequence or roster')
    layers, pos, carry, demands = np.arange(len(hot))[:, None], 0, np.zeros_like(hot), np.zeros((3, len(first), *hot.shape), dtype=bool)
    for step, (raw, final, retain) in enumerate(zip(first, selected, kept)):
        if raw.ndim != 3 or raw.shape != final.shape or raw.shape[1] != len(hot) or not raw.shape[-1] or type(retain) is not int or not 1 <= retain <= len(raw) <= width: raise ValueError('invalid layer shape or retained input count')
        orig, prot, act = demands[:, step]; prot[:] = carry; prefix = carry.copy()
        for i, (x, y) in enumerate(zip(raw, final)):
            for mask, ids in ((orig, x), (act, y)):
                if ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= hot.shape[1]).any() or not np.diff(np.sort(ids, axis=-1), axis=-1).all(): raise ValueError('invalid or repeated expert ID')
                mask[layers, ids] = True
            if (pos + i) % width == 0: prefix.fill(False)
            same = x[:, :, None] == y[:, None, :]
            if np.any(~hot[layers, x] & ~same.any(-1)) or np.any(~same.any(-2) & ~prefix[layers, y]): raise ValueError('recovery used an unavailable expert')
            prefix[layers, x] = ~hot[layers, x]
            if i + 1 == retain: carry = prefix.copy()
        pos += retain
        if pos % width == 0: carry.fill(False)
    return tuple(demands)
def _repayments(previous, provisional, limit):
    cum = np.maximum.accumulate(np.maximum(previous.sum() + np.cumsum(provisional - previous) - limit, 0))
    return np.diff(cum, prepend=0)
def replay(initial, original, protected, actual, *, rule='lru', decay=0.96, debt_limit=None):
    if debt_limit is not None and (type(debt_limit) is not int or debt_limit < 0): raise ValueError('expected a nonnegative integer debt limit or None')
    if original.ndim != 3 or not all(original.shape) or initial.shape != original.shape[1:] or original.shape != protected.shape or original.shape != actual.shape or any(a.dtype != np.bool_ for a in (initial, original, protected, actual)) or rule not in ('lru', 'lfu') or type(decay) not in (int, float) or not 0 < decay <= 1: raise ValueError('expected aligned boolean masks and a supported eviction rule')
    n, layers, experts = original.shape; bounded = debt_limit is not None and debt_limit < initial.size; cap = initial.sum(1)
    if not cap.all() or np.any((original | protected).sum(-1) > cap): raise ValueError('insufficient slots for simultaneous demands and pins')
    if np.any(actual & ~(protected | original)): raise ValueError('recovered request outside the shadow roster')
    shadow, real, last = initial.copy(), initial.copy(), np.full_like(initial, -1, dtype=np.int64)
    use, freq, row, rank = last.copy(), initial.astype(np.float64), np.arange(layers)[:, None], np.arange(experts)
    counters = {k: np.empty((n, layers), dtype=np.int64) for k in ('shadow', 'real', 'owed', 'topup', 'extra_hits', 'extra_ids', 'pins')}
    balance = owed = np.zeros(layers, dtype=np.int64)
    for t, (need, pin, demand) in enumerate(zip(original, protected, actual)):
        if np.any(pin & ~(shadow & real)): raise ValueError('an epoch pin is not resident in both caches')
        fault = need & ~shadow; count = fault.sum(1); unavail = ~shadow | need | pin
        if rule == 'lfu': freq *= decay; freq[fault] = 0.0; freq[need] += 1.0; order = np.lexsort((last, freq, unavail), axis=1)
        else: order = np.argsort(np.where(unavail, n + 1, last), axis=1, kind='stable')
        shadow[row, order] &= ~(rank < count[:, None]); shadow |= need; last[need] = t
        hits = extra = (demand & ~need).sum(1); admit = demand; topup = np.zeros_like(owed)
        if bounded:
            missing = shadow & ~(real | demand); topup = _repayments(owed, missing.sum(1), debt_limit)
            if np.any(topup):
                elig = missing & fault
                if np.any(topup > elig.sum(1)): raise AssertionError('repayment exceeds new virtual faults')
                prio = np.argsort(np.where(elig, -use, n + 1), axis=1, kind='stable')
                admit = demand.copy(); admit[row, prio] |= rank < topup[:, None]
        loads = (admit & ~real).sum(1); victims = np.argsort(np.where(real & ~shadow, use, n + 1), axis=1, kind='stable')
        real[row, victims] &= ~(rank < loads[:, None]); real |= admit; use[demand] = t; prev = owed; owed = (shadow & ~real).sum(1)
        if bounded and np.any(prev.sum() + np.cumsum(owed - prev) > debt_limit): raise AssertionError('layer visit exceeded shared debt limit')
        balance += count - loads
        if np.any(owed + loads > prev + count) or np.any(owed > balance) or np.any(hits != (demand & ~need & real).sum(1)) or np.any(shadow.sum(1) != cap) or np.any(real.sum(1) != cap) or np.any((need | pin) & ~shadow) or np.any(demand & ~real): raise AssertionError('cache invariant failed')
        for k, v in (('shadow', count), ('real', loads), ('owed', owed), ('topup', topup), ('extra_hits', hits), ('extra_ids', extra), ('pins', pin.sum(1))): counters[k][t] = v
    return counters
