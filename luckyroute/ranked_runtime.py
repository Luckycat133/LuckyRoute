"""Low-overhead verifier replacement in a private, single-stream worker.

The policy matches forecast_runtime. Slot loads and metadata updates
still belong to the engine. Retain aggregate counts and a digest of
ordered IDs instead of tracing each slot transition and each victim.
"""
from __future__ import annotations

from functools import wraps
import hashlib
import struct
import threading

import numpy as np

from . import eviction_forecast as forecast
from .pin_runtime import PhysicalAdapter


def choose(residents, protected, key, required):
    """Select one victim without exposing a demanded ID to replacement."""
    selected = min(residents-protected, key=key, default=None)
    if selected is None or selected in required:
        raise RuntimeError("no valid eviction candidate")
    return selected


class PackedRanks:
    """Order by predicted reuse, then last invocation, then expert ID.

    After t completed invocations last lies in [0,t]. The integer key
    therefore preserves the full lexicographic ordering including ties.
    One rank vector serves every eviction in the same layer and call.
    """

    def __init__(self, blocks, hot, table, rule):
        self.history = forecast.History(blocks, hot)
        self._hot = hot
        self._table = np.asarray(table)
        if (rule not in ("forecast", "roster") or self._table.shape != (560,)
                or self._table.dtype.kind not in "iu" or self._table.min() < 0
                or self._table.max() > forecast.SCALE):
            raise ValueError("expected a known rank rule and a 560-cell table")
        self._rule = rule
        self._ids = np.arange(hot.shape[1], dtype=np.int64)
        self._demand = np.zeros_like(hot)
        self._time = 0
        self._keys = None

    def layer(self, lid):
        if self._keys is None:
            risk = self._hot if self._rule == "roster" else self._table[self.history.buckets()]
            stride = self._time+1
            if stride * (forecast.SCALE+1) * self._ids.size > 2**63:
                raise OverflowError("ranking history is too long")
            order = stride*risk.astype(np.int64) + self.history.last
            self._keys = order*self._ids.size + self._ids
        return self._keys[lid].tolist()

    def observe(self, ordered):
        """Record actual demand, including rejected rows, once per expert."""
        self._demand.fill(False)
        for lid, ids in enumerate(ordered):
            self._demand[lid, ids] = True
        self.history.observe(self._demand)
        self._time += 1
        self._keys = None


class RankedAdapter(PhysicalAdapter):
    """Keep gate, history boundary and cycle checks identical across arms."""

    def __init__(self, runtime, generator, mx, slot_type, *, limits, rule, table, blocks, observe):
        if rule not in ("plain", "roster", "forecast") or not callable(observe):
            raise ValueError("invalid ranked replacement rule or observer")
        super().__init__(runtime, generator, mx, slot_type, limits=limits,
                         protect=False, observe=observe)
        self._rule = rule
        hot = np.asarray(runtime._logical_slots) >= 0
        self._inputs = (np.array(blocks, copy=True), hot, np.array(table, copy=True), rule)
        if rule != "plain":
            PackedRanks(*self._inputs)
        self._ranks = None
        self._lookups = self._misses = self._victims = 0
        self._pack = {w: struct.Struct(f"<{w*self._k}H").pack for w in range(1, 9)}

    def _gate(self, method):
        native = super()._gate(method)

        @wraps(native)
        def route(*args, **kwargs):
            if self._inside and self._snapshot is None and self._rule != "plain":
                self._ranks = PackedRanks(*self._inputs)
            return native(*args, **kwargs)
        return route

    def _ensure(self, method):
        @wraps(method)
        def ensure(bank, ids, **kwargs):
            if not self._inside:
                return method(bank, ids, **kwargs)
            table = getattr(bank, "_slot_table_mx", None)
            link = self._tables.get(id(table))
            if (self._owner != threading.get_ident() or self._active is not None
                    or link is None or link[0] is not table or link[1] in self._records
                    or kwargs.get("is_prefill") or bank.capacity != self.rt.caps[link[1]]
                    or len(ids) != self._width*self._k):
                raise RuntimeError("unexpected verifier bank access")
            lid = link[1]
            # The native loader has already materialized these IDs on the host.
            self._records[lid] = tuple(ids)
            hits, misses = bank.hits, bank.misses
            self._active = bank, lid
            self._key = None
            try:
                result = method(bank, ids, **kwargs)
            finally:
                self._active = self._key = None
            self._misses += bank.misses-misses
            self._lookups += (bank.hits-hits)+(bank.misses-misses)
            return result
        return ensure

    def _victim(self, method):
        @wraps(method)
        def victim(bank, protected, *, incoming=None):
            if not self._inside:
                return method(bank, protected, incoming=incoming)
            if (self._owner != threading.get_ident() or self._active is None
                    or self._active[0] is not bank):
                raise RuntimeError("replacement outside the expected verifier load")
            self._victims += 1
            if self._rule == "plain":
                return method(bank, protected, incoming=incoming)
            if self._key is None:
                self._key = self._ranks.layer(self._active[1]).__getitem__
            selected = choose(bank.slot_of.keys(), protected, self._key, self._records[self._active[1]])
            # Use the native path even for forced choices. It owns deferred
            # hits and both heaps needed by later prefill and draft steps.
            only = bank.slot_of.keys()-{selected}
            actual = method(bank, only | protected, incoming=incoming)
            if actual != selected:
                raise RuntimeError("loader did not honor the selected victim")
            return actual
        return victim

    def _publish(self, step, width, kept):
        try:
            if len(self._records) != len(self.limits):
                raise RuntimeError("incomplete verifier cycle")
            rows = [self._records[i] for i in range(len(self.limits))]
            if self._ranks is not None:
                self._ranks.observe(rows)
            pack = self._pack[width]
            payload = b"".join(pack(*ids) for ids in rows)
            self._callback(step, width, kept, self._lookups, self._misses,
                           self._victims, hashlib.sha256(payload).digest())
        except BaseException:
            self._step = None
            raise
        finally:
            self._records.clear()
            self._tables.clear()
            self._lookups = self._misses = self._victims = 0

    def close(self):
        super().close()
        self._ranks = None
