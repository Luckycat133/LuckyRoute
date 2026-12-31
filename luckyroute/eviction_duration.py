"""Price how long a displacement keeps using a shared miss budget.

A new hole is a reference resident we evict at this visit. Under
demand-only admission it stays a hole until the *reference* next
requests or evicts that expert. A fixed reference stream therefore
provides labels without running the candidate. Charge one unit of
occupancy at the end of every call for each surviving hole.

Only training uses future events. At inference the predictor observes
the current demand and the reference's announced victims, and advances
its history exactly once per call.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import eviction_forecast as fc

H = fc.HORIZON
CELLS = 560
# Missing from the reference, evicted now, or remaining after service.
STATUS = 3
PREMIUM = fc.SCALE // 16


def labels(demand, victims, horizon=H):
    """Return future use, demand before eviction and capped duration.

    Each exposure starts *after* the current reference decision. The last
    call contributes one occupancy unit even for a never-requested ID.
    """
    if (type(horizon) is not int or horizon <= 0 or not isinstance(demand, np.ndarray)
            or not isinstance(victims, np.ndarray) or demand.dtype != np.bool_
            or victims.dtype != np.bool_ or demand.shape != victims.shape
            or demand.ndim != 3 or not all(demand.shape) or (demand & victims).any()):
        raise ValueError("expected disjoint boolean event arrays and a positive horizon")
    horizon = min(horizon, len(demand))
    reuse = np.empty_like(demand)
    adverse = np.empty_like(demand)
    life = np.empty(demand.shape, dtype=np.int32)
    next_use = np.full(demand.shape[1:], len(demand), dtype=np.int64)
    next_out = next_use.copy()
    for t in range(len(demand)-1, -1, -1):
        reuse[t] = (next_use < len(demand)) & (next_use-t <= horizon)
        adverse[t] = reuse[t] & (next_use < next_out)
        life[t] = np.minimum(np.minimum(next_use, next_out)-t, horizon)
        next_use[demand[t]] = t
        next_out[victims[t]] = t
    return reuse, adverse, life


def events(rows, shape):
    """Convert calls already checked by physical_trace.audit into dense events."""
    if not rows or len(shape) != 2 or min(shape) <= 0 or len(rows[0][2]) != shape[0]:
        raise ValueError("missing layers or calls")
    start = np.zeros(shape, dtype=bool)
    demands = np.zeros((len(rows), *shape), dtype=bool)
    victims = np.zeros_like(demands)
    for layer, event in enumerate(rows[0][2]):
        start[layer, list(event.initial)] = True
    for t, (_, _, group) in enumerate(rows):
        if len(group) != len(start):
            raise ValueError("missing layer events")
        for layer, event in enumerate(group):
            demands[t, layer, list(event.ids)] = True
            victims[t, layer, list(event.victims)] = True
    return start, demands, victims


class State:
    """Track the reference after each atomic layer decision, independently of candidate choices."""

    def __init__(self, blocks, hot, initial):
        self.history = fc.History(blocks, hot)
        if (not isinstance(initial, np.ndarray) or initial.dtype != np.bool_
                or initial.shape != hot.shape):
            raise ValueError("invalid starting state")
        self.resident = initial.copy()

    def advance(self, demand, victims):
        """Return cell IDs for all layers. Each layer sees only its own current decision."""
        if (demand.shape != self.resident.shape or victims.shape != demand.shape
                or demand.dtype != np.bool_ or victims.dtype != np.bool_
                or (victims & (~self.resident | demand)).any()):
            raise ValueError("invalid reference transition")
        self.resident[victims] = False
        self.resident[demand] = True
        cells = self.history.buckets() + np.where(self.resident, 2*CELLS, victims*CELLS)
        self.history.observe(demand)
        return cells


def _shrink(exposures, sums, bound):
    # Pool over rank octiles. Two additional observations at zero and
    # 'bound' make the mean well defined even in an empty stratum.
    def pool(arr):
        return np.repeat(arr.reshape(-1, 8).sum(1), 8)
    n = exposures.astype(object)
    s = sums.astype(object)
    num = s*(pool(n)+2) + fc.SMOOTH*(pool(s)+bound)
    den = (n+fc.SMOOTH)*(pool(n)+2)*bound
    return ((2*fc.SCALE*num+den)//(2*den)).astype(np.int64)


@dataclass(frozen=True, eq=False)
class Estimates:
    plain: np.ndarray
    reuse: np.ndarray
    adverse: np.ndarray
    duration: np.ndarray

    def __post_init__(self):
        for key, table in vars(self).items():
            n = CELLS if key == "plain" else CELLS*STATUS
            if (not isinstance(table, np.ndarray) or table.shape != (n,) or table.dtype.kind != "i"
                    or table.dtype.itemsize < 4 or table.min() < 0 or table.max() > fc.SCALE):
                raise ValueError("invalid duration table")
        if np.any(self.adverse > self.reuse):
            raise ValueError("adverse event implies future demand")

    def prices(self):
        """Use the same scale for all controlled comparisons.

        Outside the reference, every method with status information
        uses the estimated next-H-call reuse probability. Inside, use a
        sequence of controls that change one term at a time.
        """
        inside = np.arange(STATUS*CELLS) >= 2*CELLS
        risk = np.where(inside, self.adverse, self.reuse)
        rent = (PREMIUM*self.duration + fc.SCALE//2)//fc.SCALE
        return dict(pooled=np.tile(self.plain, STATUS)+PREMIUM*inside,
                    status=self.reuse+PREMIUM*inside, competing=risk+PREMIUM*inside,
                    duration=risk+rent*inside, free=risk)


def fit(blocks, hot, samples):
    """Fit fixed-point prices on a separate set of full reference traces."""
    sums = np.zeros((4, STATUS*CELLS), dtype=np.int64)
    for start, demands, victims in samples:
        reuse, adverse, life = labels(demands, victims)
        state = State(blocks, hot, start)
        for t, demand in enumerate(demands):
            cell = state.advance(demand, victims[t])
            # Exclude current demands even when their request is a miss.
            ix = cell[~demand]
            sums[0] += np.bincount(ix, minlength=STATUS*CELLS)
            for k, outcome in enumerate((reuse, adverse, life), 1):
                sums[k] += np.bincount(ix, weights=outcome[t][~demand],
                                       minlength=STATUS*CELLS).astype(np.int64)
    counts = sums[0]
    if not counts.any():
        raise ValueError("no training exposures")
    pooled = sums[:2].reshape(2, STATUS, CELLS).sum(1)
    return Estimates(_shrink(*pooled, 1), _shrink(counts, sums[1], 1),
                     _shrink(counts, sums[2], 1), _shrink(counts, sums[3], H))

