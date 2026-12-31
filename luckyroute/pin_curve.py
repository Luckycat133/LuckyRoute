"""Quality vs. cold-credit capacity on fixed, retained verifier rows.

A row consists of an ordered list of cold native IDs and the subset bought
by the proposal. A paid ID can enter after serving the row. An unpaid ID
can only be recovered if still present on entry. Eviction is free. These
are logical pins, not a simulation of the physical cache.

The stack computation specializes the inclusion principle of Mattson et al.
(IBM Systems Journal, 1970, doi:10.1147/sj.92.0078) to simultaneous reads
with conditional admission. The offline curve uses unit-cost flow on
purchase intervals, allowing any prefix of the possible future hits.
"""
from __future__ import annotations

from collections import Counter
from numbers import Integral

from ._interval_flow import max_rewards


def _rows(rows):
    for native, paid in rows:
        x, b = tuple(native), tuple(paid)
        if (any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in x+b)
                or len(set(x)) != len(x) or len(set(b)) != len(b) or not set(b).issubset(x)):
            raise ValueError("expected ordered distinct cold IDs and a paid subset")
        yield x, frozenset(b)


def _rank_after(rank, native, paid):
    """Ordered dict of IDs by recency, with the first capacity admitting each.

    Read all hits before updating. Every purchased ID can enter at size 1.
    Place items in recency order into the earliest free rank >= their bound.
    Only the bound 1 can repeat. For capacity c, the first c items with
    bound <= c therefore fit in [1,c]. A free hole below a rejected bound
    would require a duplicate bound above the hole. The resulting list
    restricted to ranks <= c is exactly the truncated move-to-front list.
    """
    touched = [i for i in native if i in paid or i in rank]
    order = touched + [j for j in rank if j not in native]
    return _park(rank, order, paid)


def _park(rank, order, paid):
    """Apply any common priority order to all capacities simultaneously."""
    new = {}
    free = -1  # Infinite bitset. Bit 0 is rank 1.
    for i in order:
        minimum = 1 if i in paid else rank[i]
        eligible = free & (-1 << (minimum-1))
        bit = eligible & -eligible
        new[i] = bit.bit_length()
        free ^= bit
    return new


def stack_curve(rows):
    """Count unpaid native misses at all sizes 0 through all distinct purchases."""
    rank = {}
    histogram = Counter()
    misses = 0
    for native, paid in _rows(rows):
        misses += len(native)-len(paid)
        for i in native:
            if i not in paid and i in rank:
                histogram[rank[i]] += 1
        rank = _rank_after(rank, native, paid)
    out = [misses]
    for capacity in range(1, len(rank)+1):
        out.append(out[-1]-histogram[capacity])
    return tuple(out)


def _savings(episodes, sizes):
    """Maximum saved hits for each pin budget by successive augmentation."""
    choices = [(start, [(t, r) for r, t in enumerate(hits, 1)]) for start, hits in episodes]
    return max_rewards(choices, sizes)[0]


def offline_curve(rows):
    """Exact minimum omissions vs. capacity with free dropping, no speculative credit.

    Split each expert at every purchase. Keeping it until the j-th unpaid
    appearance saves j hits. Unpaid appearances before the first purchase
    are impossible to serve. Even an oracle cannot revive an expired pin
    without a new purchase. One timeline flow unit represents one pin.
    """
    latest = {}
    episodes = []
    misses = 0
    for t, (native, paid) in enumerate(_rows(rows)):
        for i in native:
            if i in paid:
                latest[i] = (t, [])
            else:
                misses += 1
                if i in latest:
                    episode = latest[i]
                    if not episode[1]:
                        episodes.append(episode)
                    episode[1].append(t)
    saved = _savings(episodes, len(latest))
    if saved[-1] != sum(len(hits) for _, hits in episodes):
        raise AssertionError("unlimited credit missed an available purchase")
    return tuple(misses-value for value in saved)

