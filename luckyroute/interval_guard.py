"""Optional pin retention with a hard limit on extra loads in *every* interval.

One stream of atomic layer visits. The reference replacement policy sees the
same requests and announces its actual eviction set each time. Both caches
admit exactly the missing demand and never bypass, prefetch or evict early.
An absent logical credit is still valid for routing, but needs a load on use.
No changes to the reference cache are required.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Visit:
    misses: int
    reference_misses: int
    victims: frozenset
    pin_misses: int
    pin_victims: int
    displaced: int
    excess: int
    new_displacements: int


def _set(values):
    ids = frozenset(values)
    if len(ids) != len(values) or any(type(e) is not int or e < 0 for e in ids):
        raise ValueError("expected distinct nonnegative integer IDs")
    return ids


def _choose(actual, target, demand, pins, last, m, room):
    """Greedy minimum-loss basis with at most 'room' victims in target.

    First protect as many active pins as possible, then prefer newer pins.
    For ties stay close to the reference, then evict the least recently
    requested item and finally the smaller ID. Pins are newest first.
    """
    if not m:
        return frozenset()
    available = actual-demand
    rank = {x: len(pins)-i for i, x in enumerate(pins)}
    outside = available-target
    key = lambda x: (rank.get(x, 0), last.get(x, -1), x)
    # The first m from outside suffice if we cannot or need not deviate.
    free = sorted(outside, key=key)[:m]
    if room <= 0 or not (rank.keys() & set(free)):
        return frozenset(free)
    inside = sorted(available & target, key=key)[:min(m, room)]
    # The stable merge gives outside candidates precedence at equal value.
    return frozenset(sorted(free+inside, key=lambda x: rank.get(x, 0))[:m])


def _priced(actual, target, demand, values, last, m, room, premium):
    """Minimum sum of integer victim values plus a premium per new hole.

    The best m outside victims are a feasible fallback. Replace the most
    valuable of those with cheaper inside victims until the budget binds
    or no strict improvement remains. Partial ties favor the reference.
    """
    if not m:
        return frozenset()
    eligible = actual-demand
    if (not isinstance(values, (tuple, list)) or max(eligible) >= len(values)
            or any(type(values[i]) is not int or values[i] < 0 for i in eligible)):
        raise ValueError("expected one nonnegative integer value per candidate")
    key = lambda e: (values[e], last.get(e, -1), e)
    outside = sorted(eligible-target, key=key)[:m]
    if room <= 0 or values[outside[-1]] <= premium:
        return frozenset(outside)
    inside = sorted(eligible & target, key=key)
    r = 0
    while r < min(room, m, len(inside)) and values[inside[r]]+premium < values[outside[-1-r]]:
        r += 1
    return frozenset(outside[:m-r]+inside[:r])


class IntervalGuard:
    """Causal simulator. Reset once per independent comparison, never per layer.

    The cap is shared across layers. For every contiguous range of visits
    the number of actual misses minus reference misses is at most 'limit'.
    No reference lookahead or advance purchases are used. Limits count unit
    loads, with no conversion to time. Calls to visit must be serialized.
    """

    def __init__(self, initial, caps, limit):
        if (not isinstance(caps, (list, tuple)) or not caps or len(initial) != len(caps)
                or type(limit) is not int or limit < 0
                or any(type(c) is not int or c <= 0 for c in caps)):
            raise ValueError("expected a nonnegative interval limit and positive layer capacities")
        self._caps = tuple(caps)
        self._actual = [_set(x) for x in initial]
        if any(len(s) > c for s, c in zip(self._actual, caps)):
            raise ValueError("initial cache exceeds capacity")
        self._reference = list(self._actual)
        self._recent = [{} for _ in caps]
        self._step = 0
        self._limit = limit
        self._excess = self._displaced = 0

    def caches(self, layer):
        """Return immutable actual and reference ID sets."""
        return self._actual[layer], self._reference[layer]

    def visit(self, layer, demand, reference_victims, *, pins=(), values=None, premium=0):
        """Choose safe victims, optionally with integer retention values by ID.

        Values replace pin priority. Pins are still counted for diagnostics.
        Premium is in the same units as the values. Neither affects the
        physical cap, which always counts extra loads.
        """
        if (type(layer) is not int or not 0 <= layer < len(self._caps)
                or not isinstance(pins, (tuple, list))):
            raise ValueError("expected a layer and an ordered pin list")
        if type(premium) is not int or premium < 0 or (values is None and premium):
            raise ValueError("a nonnegative premium requires explicit retention values")
        demand, victims, pinned = map(_set, (demand, reference_victims, pins))
        a, b = self.caches(layer)
        cap = self._caps[layer]
        ma, mb = demand-a, demand-b
        if (not demand or len(demand) > cap or not victims <= b-demand
                or len(victims) != max(0, len(b)+len(mb)-cap)):
            raise ValueError("infeasible reference eviction or demand")
        target = (b-victims) | demand
        # Largest nonnegative excess of a suffix ending at this visit.
        excess = max(0, self._excess+len(ma)-len(mb))
        # Each old hole requested now disappears. Further old holes may
        # disappear if the reference evicts their IDs. No new hole yet.
        mandatory = self._displaced - len(b-a) + len(target-(a | demand))
        room = self._limit - excess - mandatory
        if room < 0:
            raise AssertionError("reference fallback infeasible")
        count = max(0, len(a)+len(ma)-cap)
        if values is None:
            chosen = _choose(a, target, demand, pins, self._recent[layer], count, room)
        else:
            chosen = _priced(a, target, demand, values, self._recent[layer], count, room, premium)
        updated = (a-chosen) | demand
        displaced = mandatory + len(chosen & target)
        if (len(chosen) != count or not chosen <= a-demand or len(updated) != len(target)
                or displaced != self._displaced - len(b-a) + len(target-updated)
                or displaced + excess > self._limit):
            raise AssertionError("invalid interval protection decision")
        self._actual[layer], self._reference[layer] = updated, target
        self._displaced, self._excess = displaced, excess
        self._recent[layer].update(dict.fromkeys(demand, self._step))
        self._step += 1
        return Visit(len(ma), len(mb), chosen, len(ma & pinned), len(chosen & pinned),
                     displaced, excess, displaced-mandatory)

