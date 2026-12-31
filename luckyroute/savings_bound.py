"""Checkable upper bounds on attainable savings at any interval limit.

A variable reserves a return (gain one) or permits losing a reference
hit (cost one). Each inequality accounts for holes that must still be
open at a specified cut, plus excess over a specified suffix. A producer
may search for useful inequalities and multipliers numerically. Checking
a bound requires only exact arithmetic on the recorded trace.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .return_schedule import ReturnSchedule


class Cut(NamedTuple):
    """All dates are zero-based global visits. T is one past the last."""

    r: int  # inclusive global endpoint, or T for a local capacity test
    u: int  # start of the suffix, r+1 for the empty suffix
    anchors: tuple[int, ...]  # global visit index per relevant layer, -1 elsewhere


class CutModel:
    def __init__(self, problem: ReturnSchedule):
        self.jobs, self.hits = problem.returns, problem.hits
        self.times = [np.asarray(t, dtype=np.int64) for t in problem._times]
        self.layers = np.array([l for l, _, _ in problem.stream], dtype=np.int64)
        self.size = len(self.layers)
        last = [dict.fromkeys(b, -1) for b in problem.initial]
        spells, previous = [], {}
        for t, (layer, demand, victims) in enumerate(problem.stream):
            for e in victims:
                p = last[layer].pop(e)
                previous[t, e] = p
                spells.append((layer, p, t))
            for e in demand:
                if e in last[layer]:
                    previous[t, e] = last[layer][e]
                last[layer][e] = t
        for layer, residents in enumerate(last):
            spells.extend((layer, p, self.size) for p in residents.values())

        # An event is keyed by (global visit, expert). Only evictions with
        # a return and actual hits get variables. Their next demand q is
        # a real visit. The first reference touch a after p (-1 for initial
        # occupancy) is either that eviction or the hit itself (a=q).
        gaps = [(previous[j.start, j.expert], j.start, j.end) for j in self.jobs]
        gaps.extend((previous[q, x], q, q) for q, x in self.hits)
        self.p, self.a, self.q = np.asarray(gaps, dtype=np.int64).reshape(-1, 3).T
        self.layer = self.layers[self.q]
        self.s_layer, self.s_prev, self.s_end = np.asarray(spells, dtype=np.int64).reshape(-1, 3).T
        self.profit = np.ones(len(gaps), dtype=np.int64)
        self.profit[len(self.jobs):] = -1
        self._grids = None

    def row(self, cut: Cut, limit: int):
        """A valid inequality coeff @ (reservations, losses) <= rhs."""
        r, u, anchors = cut
        if (type(limit) is not int or limit < 0 or type(r) is not int or not 0 <= r <= self.size
                or type(u) is not int or not 0 <= u <= r+1 or len(anchors) != len(self.times)
                or any(type(t) is not int or (t != -1 and (
                    not 0 <= t <= r or t == self.size or self.layers[t] != layer))
                       for layer, t in enumerate(anchors))):
            raise ValueError("invalid cut, layer or suffix")
        local = r == self.size
        if local and (u != r+1 or sum(t != -1 for t in anchors) != 1):
            raise ValueError("local capacity requires one anchor and no suffix")
        chosen = np.asarray(anchors, dtype=np.int64)
        t = chosen[self.layer]
        crosses = (self.p < t) & (t < self.q) & (self.a <= r)
        suffix = (u <= self.q) & (self.q <= r)
        coeff = self.profit * (crosses.astype(np.int64)-suffix)
        # Count nondemanded residents at the anchor whose next event is
        # a reference eviction by r, including nonreturning victims. At
        # the terminal sentinel also count residents never touched again.
        t = chosen[self.s_layer]
        capacity = np.count_nonzero((self.s_prev < t) & (t < self.s_end) & (self.s_end <= r))
        return coeff, int(capacity) + (0 if local else limit)

    def dual_bound(self, limit, scale, terms):
        """Check the weighted inequalities, rounding disjoint supports separately.

        For integral multipliers one sum suffices. Otherwise subtract the
        integral part first. The remaining objective is still integral on
        binary points, including its restriction to any subset of variables.
        """
        terms = list(terms)
        if (type(scale) is not int or scale <= 0 or type(limit) is not int or limit < 0
                or any(type(w) is not int or w < 0 for _, w in terms)):
            raise ValueError("expected positive scale and nonnegative multipliers and limit")
        # Every variable belongs to just one layer. Its coefficient is
        # +/- (one anchor bit minus one suffix bit), so this bounds the
        # absolute value of every intermediate residual, not only the last.
        if scale+sum(w for _, w in terms) > np.iinfo(np.int64).max:
            raise ValueError("multiplier overflow")
        residual = self.profit * scale
        bound = 0
        fractional = []
        for cut, weight in terms:
            coeff, rhs = self.row(cut, limit)
            residual -= weight*coeff
            whole, rest = divmod(weight, scale)
            bound += whole*rhs
            if rest:
                fractional.append((rest*rhs, np.flatnonzero(coeff)))
        # The total, unlike each residual, may exceed int64.
        total = sum(map(int, residual[residual > 0]))
        if not fractional:
            return bound + total//scale
        return bound + _round_components(fractional, residual, total, scale)

    def _prepare_grids(self):
        """Each gap adds a rectangle in (anchor, cut) coordinates."""
        grids = []
        for layer, times in enumerate(self.times):
            n = len(times)
            if not n:
                continue
            mask = self.s_layer == layer
            starts = np.searchsorted(times, self.s_prev[mask], side="right")
            ends = np.searchsorted(times, self.s_end[mask])
            delta = np.zeros((n+1, n+1), dtype=float)
            np.add.at(delta, (starts, ends), -1)
            np.add.at(delta, (ends, ends), 1)
            k = np.flatnonzero(self.layer == layer)
            lo = np.searchsorted(times, self.p[k], side="right")
            hi = np.searchsorted(times, self.q[k])
            when = np.searchsorted(times, self.a[k])
            grids.append((layer, times, delta, k, lo, hi, when))
        self._grids = grids

    def separate(self, values, limit, *, tol=1e-8, batch=32):
        """Find violated rows for a fractional point, including a worst one.

        This routine only proposes rows. It makes no feasibility or
        optimality claim based on floating-point tolerances.
        """
        v = np.asarray(values, dtype=float)
        if (v.shape != self.profit.shape or not np.all(np.isfinite(v)) or np.any(v < -tol)
                or np.any(v > 1+tol) or type(limit) is not int or limit < 0
                or not np.isfinite(tol) or tol < 0 or type(batch) is not int or batch <= 0):
            raise ValueError("invalid separation input")
        if not self.size:
            return []
        if self._grids is None:
            self._prepare_grids()
        delta = np.zeros(self.size)
        weight = self.profit*v
        anchors = {}
        rows = []
        for layer, times, base, ids, lo, hi, when in self._grids:
            count = base.copy()
            np.add.at(count, (lo, when), weight[ids])
            np.add.at(count, (hi, when), -weight[ids])
            np.cumsum(count, axis=0, out=count)
            np.cumsum(count, axis=1, out=count)
            # t cannot be later than the cut. Prefer the latest anchor
            # when several visits give the same bound. Omitting a layer (-1)
            # is valid whenever its maximum local term is nonpositive.
            n = len(times)
            count[np.tril_indices(n+1, -1)] = -np.inf
            best = n-1-np.argmax(count[n-1::-1], axis=0)
            heights = count[best, np.arange(n+1)]
            omitted = heights <= 0
            anchors[layer] = np.where(omitted[:-1], -1, times[best[:-1]])
            capped = np.maximum(heights, 0.0)
            delta[times] = np.diff(capped[:-1], prepend=0)
            if capped[-1] > tol:
                point = [-1]*len(self.times)
                if not omitted[-1]:
                    point[layer] = int(times[best[-1]])
                rows.append((float(capped[-1]), Cut(self.size, self.size+1, tuple(point))))

        # Cumulative variation in paid misses. A suffix starts just
        # after a minimum prefix (including the empty prefix).
        prefix = np.cumsum(np.bincount(self.q, weights=-weight, minlength=self.size))
        minima = np.minimum.accumulate(np.r_[0., prefix])
        endpoints = np.arange(self.size+1)
        start = np.maximum.accumulate(np.where(np.r_[0., prefix] == minima, endpoints, 0))
        gap = np.cumsum(delta)+prefix-minima[1:]-limit
        peaks = np.flatnonzero((gap > tol) & (gap > np.r_[-np.inf, gap[:-1]])
                               & (gap >= np.r_[gap[1:], -np.inf]))
        for r in peaks[np.argsort(-gap[peaks], kind="stable")[:batch]]:
            point = [-1]*len(self.times)
            for layer, local in anchors.items():
                i = np.searchsorted(self.times[layer], r, side="right")-1
                if i >= 0:
                    point[layer] = int(local[i])
            rows.append((gap[r], Cut(int(r), int(start[r+1]), tuple(point))))
        return [c for _, c in sorted(rows, reverse=True)[:batch]]


def _round_components(rows, residual, total, scale):
    """Group fractional rows sharing a nonzero variable, including loss columns."""
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owner = {}
    for i, (_, support) in enumerate(rows):
        for variable in support:
            other = owner.setdefault(variable, i)
            parents[root(other)] = root(i)

    parts = [0]*len(rows)
    for i, (weighted_rhs, _) in enumerate(rows):
        parts[root(i)] += weighted_rhs
    for variable, i in owner.items():
        contribution = max(0, int(residual[variable]))
        total -= contribution
        parts[root(i)] += contribution
    # Variables outside every support have integral residual / scale.
    return total//scale + sum(v//scale for v in parts)
