"""Exact offline replacement with one unit of shared interval slack.

Lazy equal-capacity caches observe simultaneous demands at one layer per
visit. The constraint after each visit is s + h <= 1. Here h counts
missing reference residents across *all* layers and s is the maximum
nonnegative suffix excess in admissions. Only this module uses hindsight.
It returns concrete evictions that can be checked without the optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from .eviction_intervals import _ids


@dataclass(frozen=True)
class Schedule:
    reference: int
    saved: int
    victims: tuple[tuple[int, ...], ...]


class _Path(NamedTuple):
    score: int
    edits: tuple | None


class _Pair(NamedTuple):
    path: _Path
    missing: int
    spare: int


def _prepare(initial, caps, visits):
    if not caps or len(initial) != len(caps) or any(type(n) is not int or n <= 0 for n in caps):
        raise ValueError("expected one positive capacity per layer")
    banks = [frozenset(_ids(items)) for items in initial]
    if any(len(b) > n for b, n in zip(banks, caps)):
        raise ValueError("initial occupancy exceeds capacity")
    stream = []
    reference = list(banks)
    loads = 0
    for layer, requested, removed in visits:
        if type(layer) is not int or not 0 <= layer < len(caps):
            raise ValueError("invalid layer")
        before = reference[layer]
        demand, victims = frozenset(_ids(requested)), frozenset(_ids(removed))
        m = len(demand-before)
        if (not demand or not victims <= before-demand
                or len(victims) != max(0, len(before)+m-caps[layer])):
            raise ValueError("invalid reference eviction or demand")
        loads += m
        reference[layer] = (before-victims) | demand
        stream.append((layer, demand, victims))
    return banks, stream, loads


def _tags(banks, stream):
    """First later touch of a resident: positive visit, negative victim ID, zero never.

    Holes expiring by eviction need their identity: that particular victim
    cannot become the new spare. A spare is absent in the reference, so
    its only possible next event is a demand, possibly never.
    """
    future = [{} for _ in banks]
    after = [None] * len(stream)
    for tick in range(len(stream), 0, -1):
        layer, demand, victims = stream[tick-1]
        state = future[layer]
        # Explicit ordering makes an optimal witness deterministic under ties.
        after[tick-1] = ({x: state.get(x, 0) for x in sorted(demand)},
                         {x: state.get(x, 0) for x in sorted(victims)})
        state.update(dict.fromkeys(demand, tick))
        for e in victims:
            state[e] = -1-e
    initial = [{x: f.get(x, 0) for x in sorted(b)} for b, f in zip(banks, future)]
    return initial, after


def optimal(initial, caps, visits):
    """Maximize net saves against the reference and return an attaining witness.

    Per active layer keep the highest-scoring history for each pair of
    future event tags. While that pair exists, all other layers must copy
    the reference. Equal caches with s=1 can never diverge again.
    """
    banks, stream, loads = _prepare(initial, caps, visits)
    present, after = _tags(banks, stream)
    frontiers = [{} for _ in banks]
    equal, retired = _Path(0, None), _Path(-1, None)
    for tick, (layer, demand, evicted) in enumerate(stream, 1):
        demand_tags, returns = after[tick-1]
        resident = present[layer]
        for e in evicted:
            del resident[e]
        for e in demand:
            resident.pop(e, None)

        # A release allows any nondemanded resident to become the next
        # hole. Store the best incoming path for each possible spare first.
        entries = {}
        staying = {}

        def record(value, victims, history):
            edits = history if victims == evicted else (tick-1, tuple(sorted(victims)), history)
            return _Path(value, edits)

        def enter(value, outside, history, old_spare=None, old_tag=None):
            for x in sorted(outside):
                q = old_tag if x == old_spare else returns[x]
                if q not in entries or value > entries[q][0]:
                    entries[q] = (value, x, outside-{x}, history)

        enter(equal.score, evicted, equal.edits)
        for p, choices in frontiers[layer].items():
            closed = p == tick or (p < 0 and -1-p in evicted)
            if closed:
                for q, pair in choices.items():
                    value = pair.path.score + int(q == tick) - int(p == tick)
                    outside = evicted - {pair.missing}
                    if q != tick:
                        outside = outside | {pair.spare}
                    history = pair.path.edits
                    if p == tick and q != tick:
                        if value > retired.score:
                            retired = record(value, outside, history)
                        continue
                    if value > equal.score:
                        equal = record(value, outside, history)
                    enter(value, outside, history, pair.spare, q)
                continue

            # The old hole persists. Either keep the undemanded spare or
            # replace it with any current reference victim. For replacement
            # only the best previous score after paying for demand matters.
            best = -1
            keep = {}
            for q, pair in choices.items():
                value = pair.path.score + int(q == tick)
                if q != tick:
                    keep[q] = pair
                if value > best:
                    best, prev, hit = value, pair, q == tick
            for x, q in returns.items():
                if q not in keep or best > keep[q].path.score:
                    outside = evicted if hit else evicted | {prev.spare}
                    path = record(best, outside-{x}, prev.path.edits)
                    keep[q] = _Pair(path, prev.missing, x)
            if keep:
                staying[p] = keep

        if entries:
            representatives = {p: e for e, p in resident.items()}
            for p, e in representatives.items():
                choices = staying.setdefault(p, {})
                for q, (score, spare, remove, history) in entries.items():
                    if q not in choices or score > choices[q].path.score:
                        path = record(score, remove | {e}, history)
                        choices[q] = _Pair(path, e, spare)
        frontiers[layer] = staying
        resident.update(demand_tags)

    best = max(equal, retired, key=lambda p: p.score)
    for by_hole in frontiers:
        for choices in by_hole.values():
            for pair in choices.values():
                if pair.path.score > best.score:
                    best = pair.path
    victims = [tuple(sorted(v)) for _, _, v in stream]
    edit = best.edits
    while edit:
        i, replacement, edit = edit
        victims[i] = replacement
    return Schedule(loads, best.score, tuple(victims))


def _verify_prepared(banks, caps, stream, loads, schedule, *, limit=1, preserve_hits=False):
    """Check the eviction sequence directly against a pre-validated stream."""
    if (type(limit) is not int or limit < 0 or type(schedule.reference) is not int
            or schedule.reference != loads or len(schedule.victims) != len(stream)
            or type(schedule.saved) is not int):
        raise ValueError("invalid limit, different trace or wrong number of eviction lists")
    actual = [set(b) for b in banks]
    ref = [set(b) for b in banks]
    displaced = [0] * len(banks)
    cost = excess = holes = 0
    for (layer, demand, victims), chosen in zip(stream, schedule.victims):
        a, b = actual[layer], ref[layer]
        evict = frozenset(_ids(chosen))
        demand_misses = demand - a
        misses = len(demand_misses)
        if preserve_hits and (demand_misses & b):
            raise ValueError("scheduled cache lost a reference hit")
        if not evict <= a or not evict.isdisjoint(demand):
            raise ValueError("invalid scheduled eviction")
        if len(evict) != max(0, len(a) + misses - caps[layer]):
            raise ValueError("invalid scheduled eviction")
        ref_misses = len(demand - b)
        prev_holes = displaced[layer]
        a.difference_update(evict)
        a.update(demand)
        b.difference_update(victims)
        b.update(demand)
        excess = max(0, excess + misses - ref_misses)
        cur_holes = len(b - a)
        holes += cur_holes - prev_holes
        displaced[layer] = cur_holes
        if excess + holes > limit:
            raise ValueError("displacement and suffix excess exceed limit")
        cost += misses
    if loads - cost != schedule.saved:
        raise ValueError("different claimed saving")
    return cost


def verify(initial, caps, visits, schedule, *, limit=1, preserve_hits=False):
    """Check the eviction sequence directly. No tags or future demands needed."""
    banks, stream, loads = _prepare(initial, caps, visits)
    return _verify_prepared(banks, caps, stream, loads, schedule, limit=limit, preserve_hits=preserve_hits)
