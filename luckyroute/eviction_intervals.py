"""Bound the savings possible under an every-interval load guarantee.

Only the lazy reference's demands and evictions are used. Each hit on a
reference miss needs one actual-only slot from that reference eviction
until the next demand. With identical starting states and capacities, the
number of those slots equals the number of missing reference residents.
A uniform bound on this number therefore also bounds overlap.

This is an offline certificate, not a replacement algorithm. Its selected
intervals need not be achievable by any cache. In particular the relaxation
can release capacity instantly even when a displaced reference ID is still
missing from the real cache.
"""
from __future__ import annotations

from heapq import heappop, heappush


def _ids(items):
    values = tuple(items)
    if any(type(k) is not int or k < 0 for k in values) or len(set(values)) != len(values):
        raise ValueError("expected distinct nonnegative integer IDs")
    return values


def return_intervals(visits):
    """Match (layer, demand, evictions) to half-open intervals in end order.

    Visits are numbered globally from zero. Both IDs and layer numbers must
    be Python integers. Deduplicate calls before passing a demanded set.
    Capacity and initial residency are checked by the physical trace reader.
    """
    absent = {}
    intervals = []
    for now, (layer, requests, victims) in enumerate(visits):
        demand, evicted = _ids(requests), _ids(victims)
        if type(layer) is not int or layer < 0 or not demand or not set(demand).isdisjoint(evicted):
            raise ValueError("expected valid layer, nonempty demand and disjoint evictions")
        for expert in demand:
            start = absent.pop((layer, expert), None)
            if start is not None:
                intervals.append((start, now))
        for expert in evicted:
            key = layer, expert
            if key in absent:
                raise ValueError("cannot evict an absent expert")
            absent[key] = now
    return tuple(intervals)


def maximum_saves(intervals, limit):
    """Maximum number of intervals of depth at most limit in O(n log n).

    Sweep endpoints. On overflow discard the active interval ending
    latest. An optimum omitting all past discards must omit one of the
    current intervals. If that is a different one, exchange the two.
    Before this start the surviving prefix was feasible, and after it
    the new interval ends no later. Thus some optimum avoids this discard
    as well. End events precede starts so the bound applies between visits.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("expected nonnegative integer capacity")
    events = []
    for i, (start, end) in enumerate(intervals):
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("expected nonempty integer interval")
        events.append((start, 1, i, end))
        events.append((end, 0, i, end))
    latest, active = [], set()
    saved = 0
    for _, opening, i, end in sorted(events):
        if opening:
            active.add(i)
            heappush(latest, (-end, i))
            if len(active) > limit:
                # Stale endpoints have already passed. Every active end
                # is strictly later, so a maximum always names a live ID.
                active.remove(heappop(latest)[1])
        elif i in active:
            active.remove(i)
            saved += 1
    return saved
