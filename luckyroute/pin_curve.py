from __future__ import annotations
from collections import Counter
from numbers import Integral
from ._interval_flow import max_rewards

def _rows(rows):
    for native, paid in rows:
        x, b = tuple(native), tuple(paid)
        if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in x + b) or len(set(x)) != len(x) or len(set(b)) != len(b) or not set(b).issubset(x):
            raise ValueError("expected ordered distinct cold IDs and a paid subset")
        yield x, frozenset(b)

def _rank_after(rank, native, paid):
    touched = [i for i in native if i in paid or i in rank]
    return _park(rank, touched + [j for j in rank if j not in native], paid)

def _park(rank, order, paid):
    new, free = {}, -1
    for i in order:
        bit = (free & (-1 << ((1 if i in paid else rank[i]) - 1)))
        bit &= -bit; new[i] = bit.bit_length(); free ^= bit
    return new

def stack_curve(rows):
    rank, histogram, misses = {}, Counter(), 0
    for native, paid in _rows(rows):
        misses += len(native) - len(paid)
        for i in native:
            if i not in paid and i in rank: histogram[rank[i]] += 1
        rank = _rank_after(rank, native, paid)
    out = [misses]
    for capacity in range(1, len(rank) + 1): out.append(out[-1] - histogram[capacity])
    return tuple(out)

def _savings(episodes, sizes): return max_rewards([(start, [(t, r) for r, t in enumerate(hits, 1)]) for start, hits in episodes], sizes)[0]

def offline_curve(rows):
    latest, episodes, misses = {}, [], 0
    for t, (native, paid) in enumerate(_rows(rows)):
        for i in native:
            if i in paid: latest[i] = (t, [])
            else:
                misses += 1
                if i in latest:
                    ep = latest[i]
                    if not ep[1]: episodes.append(ep)
                    ep[1].append(t)
    saved = _savings(episodes, len(latest))
    if saved[-1] != sum(len(hits) for _, hits in episodes): raise AssertionError("unlimited credit missed an available purchase")
    return tuple(misses - value for value in saved)
