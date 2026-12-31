"""Realize saved reference misses under a shared limit on displacement.

Offline only. Specify a subset of reference misses to turn into hits
and, optionally, reference hits we allow ourselves to lose. Compute
the minimum number of holes after *every* visit at once. A greedy
search over subsets preserves every reference hit, but need not choose
an optimal subset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .unit_displacement import Schedule, _prepare, _verify_prepared


@dataclass(frozen=True, order=True)
class Return:
    start: int
    end: int
    expert: int


def _index(banks, stream):
    """Index each reference residency spell by the event ending it.

    A demand ends a spell with a compulsory hit. An eviction ends it
    without a read, unless the next return of that victim is reserved.
    """
    layer_times = [[] for _ in banks]
    jobs, hits = {}, {}
    allowed = []
    last = [dict.fromkeys(b, -1) for b in banks]
    for i, (layer, demand, victims) in enumerate(stream):
        layer_times[layer].append(i)
        for x in demand:
            if x in last[layer]:
                hits[i, x] = last[layer][x]
            last[layer][x] = i
        for x in victims:
            del last[layer][x]
    # Reverse traversal only needs the future event map. The actual
    # post-visit cache is reconstructed in the following forward pass.
    future = [{} for _ in banks]
    tags = [None]*len(stream)
    for i in reversed(range(len(stream))):
        layer, demand, evicted = stream[i]
        row = future[layer]
        tags[i] = {x: row.get(x, len(stream)) for x in demand}
        for x in evicted:
            if x in row:
                end = -1-row[x]
                if end <= i:
                    raise ValueError("invalid reference spell")
                jobs[i, x] = Return(i, end, x)
            row[x] = i
        row.update(dict.fromkeys(demand, -1-i))

    current = [{x: row.get(x, len(stream)) for x in b} for b, row in zip(banks, future)]
    for i, (layer, demand, evicted) in enumerate(stream):
        row = current[layer]
        for x in evicted:
            del row[x]
        for x in demand:
            row.pop(x, None)
        allowed.append(sorted((end, x) for x, end in row.items() if end >= 0))
        row.update(tags[i])
    return layer_times, jobs, allowed, hits


class ReturnSchedule:
    """Demand-only equal-capacity caches with identical initial contents."""

    def __init__(self, initial, caps, visits):
        banks, stream, loads = _prepare(initial, caps, visits)
        self.initial = tuple(banks)
        self.stream = tuple(stream)
        self.reference = loads
        self.caps = tuple(caps)
        self._times, jobs, self._allowed, self._hits = _index(self.initial, self.stream)
        self.returns = tuple(sorted(jobs.values(), key=lambda job: (job.end, -job.start, job.expert)))
        self._known = frozenset(self.returns)

    @property
    def hits(self):
        """Reference hits, identified by zero-based global visit and expert."""
        return tuple(sorted(self._hits))

    def _permissions(self, losses):
        extra, permitted = {}, set()
        for t, x in losses:
            if (type(t) is not int or type(x) is not int or (t, x) not in self._hits
                    or (t, x) in permitted):
                raise ValueError("expected distinct reference hits")
            permitted.add((t, x))
            last = self._hits[t, x]
            # Any displacement after the previous demand and before the
            # allowed loss closes at t, with one additional read.
            for tick in self._times[self.stream[t][0]]:
                if last < tick < t:
                    extra.setdefault(tick, []).append((t, x))
        return permitted, extra

    def _profile(self, layer, selected, new_holes=None, extra=None):
        """Minimum hole count after each visit in one layer, or None."""
        holes, required = set(), set()
        heights = [0]
        for tick in self._times[layer]:
            _, demand, victims = self.stream[tick]
            holes.difference_update(victims, demand)
            required.difference_update(demand)
            required.update(x for x in victims if (tick, x) in selected)
            if len(holes) < len(required):
                options = self._allowed[tick]
                if extra and tick in extra:
                    options = sorted(options+extra[tick])
                for end, x in options:
                    if x not in holes and (end, x) not in selected:
                        holes.add(x)
                        if new_holes is not None:
                            new_holes[tick].append(x)
                        if len(holes) == len(required):
                            break
                else:
                    return None
            heights.append(len(holes))
        return np.asarray(heights, dtype=np.int64)

    def _selected(self, jobs):
        jobs = tuple(jobs)
        if (len(set(jobs)) != len(jobs) or not self._known.issuperset(jobs)
                or any(type(z) is not int for j in jobs for z in (j.start, j.end, j.expert))):
            raise ValueError("expected distinct returns from the input trace")
        return {(j.start, j.expert) for j in jobs}

    def _cuts(self, layer):
        # Local height zero applies until the first visit. The last
        # height persists through intervening visits to other layers.
        return np.searchsorted(self._times[layer], np.arange(len(self.stream)), side="right")

    def profile(self, jobs, *, losses=()):
        """Minimum global post-visit displacements, irrespective of budget."""
        selected = self._selected(jobs)
        _, extra = self._permissions(losses)
        total = self._total(selected, extra)
        return None if total is None else tuple(total.tolist())

    def _total(self, selected, extra, new_holes=None):
        total = np.zeros(len(self.stream), dtype=np.int64)
        for layer in range(len(self.caps)):
            heights = self._profile(layer, selected, new_holes, extra)
            if heights is None:
                return None
            total += heights[self._cuts(layer)]
        return total

    def _debt(self, selected, permitted):
        # Charge every permitted lost hit and credit only reserved returns.
        # For an actual schedule's exact hit set both inequalities are tight.
        changes = [0]*len(self.stream)
        for tick, _ in permitted:
            changes[tick] += 1
        for job in self.returns:
            if (job.start, job.expert) in selected:
                changes[job.end] -= 1
        debt = 0
        for i, delta in enumerate(changes):
            debt = changes[i] = max(0, debt+delta)
        return changes

    def certificate(self, jobs, *, losses=()):
        """Return a sufficient limit or None for impossible obligations.

        Unused loss permissions are charged. Minimizing this limit over
        complete target hit sets gives an exact decision procedure, but
        an individual target can be met by a strict superset at lower cost.
        """
        selected = self._selected(jobs)
        permitted, extra = self._permissions(losses)
        total = self._total(selected, extra)
        if total is None:
            return None
        return int((total+self._debt(selected, permitted)).max(initial=0))

    def realize(self, jobs, limit, *, losses=()):
        """Construct an eviction sequence under the conservative certificate."""
        if type(limit) is not int or limit < 0:
            raise ValueError("expected a nonnegative integer limit")
        selected = self._selected(jobs)
        permitted, extra = self._permissions(losses)
        new_holes = [[] for _ in self.stream]
        total = self._total(selected, extra, new_holes)
        if total is None:
            raise ValueError("selected returns conflict with required hits")
        if np.any(total+self._debt(selected, permitted) > limit):
            raise ValueError("conservative certificate exceeds the budget")
        actual = [set(b) for b in self.initial]
        ref = [set(b) for b in self.initial]
        displaced = [0] * len(self.caps)
        keep = [set() for _ in self.caps]
        chosen = []
        saved = holes = 0
        for t, (layer, demand, victims) in enumerate(self.stream):
            a, b = actual[layer], ref[layer]
            misses_set = demand - a
            if any((t, x) not in permitted for x in misses_set & b):
                raise AssertionError("lost a required hit")
            ref_misses = len(demand - b)
            b.difference_update(victims)
            b.update(demand)
            need = keep[layer]
            if not need <= a:
                raise AssertionError("lost a reserved expert")
            need.difference_update(demand)
            need.update(x for x in victims if (t, x) in selected)
            remove = len(a | demand) - len(b) - len(new_holes[t])
            outside = sorted(a - b - need)
            if not 0 <= remove <= len(outside):
                raise AssertionError("wrong number of outside victims")
            chosen.append(tuple(sorted(outside[:remove] + new_holes[t])))
            a.update(demand)
            a.difference_update(chosen[-1])
            prev_holes = displaced[layer]
            cur_holes = len(b - a)
            holes += cur_holes - prev_holes
            displaced[layer] = cur_holes
            if holes != total[t] or not need <= a:
                raise AssertionError("schedule disagrees with its displacement profile")
            saved += ref_misses - len(misses_set)
        result = Schedule(self.reference, saved, tuple(chosen))
        _verify_prepared(
            self.initial,
            self.caps,
            self.stream,
            self.reference,
            result,
            limit=limit,
            preserve_hits=not permitted,
        )
        return result

    def greedy(self, limit, *, backwards=False):
        """Try increasing end or decreasing start, shorter first on ties."""
        if type(limit) is not int or limit < 0:
            raise ValueError("expected a nonnegative integer limit")
        total = np.zeros(len(self.stream), dtype=np.int64)
        local = [np.zeros(len(row)+1, dtype=np.int64) for row in self._times]
        cuts = [self._cuts(layer) for layer in range(len(self.caps))]
        accepted, selected = [], set()
        jobs = (sorted(self.returns, key=lambda j: (-j.start, j.end, j.expert))
                if backwards else self.returns)
        for job in jobs:
            layer = self.stream[job.start][0]
            key = job.start, job.expert
            selected.add(key)
            heights = self._profile(layer, selected)
            if heights is not None:
                change = (heights-local[layer])[cuts[layer]]
                if not np.any(total+change > limit):
                    total += change
                    local[layer] = heights
                    accepted.append(job)
                    continue
            selected.remove(key)
        result = self.realize(accepted, limit)
        if result.saved != len(accepted):
            raise AssertionError("a maximal list cannot realize additional hits")
        return tuple(accepted), result
