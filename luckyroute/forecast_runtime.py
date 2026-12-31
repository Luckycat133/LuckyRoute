"""Verifier-only eviction by a frozen near-term demand forecast.

The parent still owns routing, slot accounting and hook lifetimes. The
engine remains responsible for victim removal, loads and slot metadata.
This adapter runs in an isolated single-stream worker, never at prefill.
"""
from __future__ import annotations

from functools import wraps

import numpy as np

from . import eviction_forecast as forecast
from .pin_runtime import PhysicalAdapter


class ForecastAdapter(PhysicalAdapter):
    """Rank eligible eviction candidates. Leave the ordinary arm unchanged."""

    def __init__(self, runtime, generator, mx, slot_type, *, limits, rule, table, blocks, observe):
        if rule not in ("plain", "forecast", "roster") or not callable(observe):
            raise ValueError("unknown replacement rule or missing observer")
        super().__init__(runtime, generator, mx, slot_type, limits=limits,
                         protect=False, observe=self._finish)
        self._mask = np.asarray(runtime._logical_slots) >= 0
        self._blocks = np.array(blocks, copy=True)
        self._table = np.array(table, copy=True)
        if (self._table.dtype.kind not in "iu" or self._table.shape != (560,)
                or self._table.min() < 0 or self._table.max() > forecast.SCALE):
            raise ValueError("expected a frozen 560-cell probability table")
        forecast.static_features(self._blocks, self._mask)
        self._rule, self._observe_call = rule, observe
        self._history = self._scores = None

    def _gate(self, method):
        native = super()._gate(method)
        if self._rule == "plain":
            return native

        @wraps(native)
        def route(*args, **kwargs):
            # Same request boundary as the device credit list. Within a
            # cycle the engine may defer or reorder the actual lookups.
            if self._inside and self._snapshot is None:
                self._history = forecast.History(self._blocks, self._mask)
                self._scores = self._score()
            return native(*args, **kwargs)
        return route

    def _score(self):
        if self._rule == "roster":
            return self._mask
        if self._rule == "forecast":
            return self._table[self._history.buckets()]
        return None

    def _victim(self, method):
        if self._rule == "plain":
            return super()._victim(method)

        def rank(bank, protected, *, incoming=None):
            if not self._inside:
                return method(bank, protected, incoming=incoming)
            layer = self._tables[id(bank._slot_table_mx)][1]
            score, last = self._scores[layer], self._history.last[layer]
            eligible = bank.slot_of.keys() - protected
            if not eligible:
                raise RuntimeError("no eligible replacement")
            selected = min(eligible, key=lambda e: (score[e], last[e], e))
            # Omitting the native call would leave stale heap, probation
            # and deferred-hit metadata when prefill resumes.
            other = protected | (bank.slot_of.keys() - {selected})
            victim = method(bank, other, incoming=incoming)
            if victim != selected:
                raise RuntimeError("loader did not honor chosen victim")
            return victim
        return super()._victim(rank)

    def _finish(self, step, width, kept, events):
        # Keep history of loader work, including rejected inputs.
        if self._rule != "plain":
            demand = np.zeros_like(self._mask)
            for layer, event in enumerate(events):
                demand[layer, list(event.ids)] = True
            self._history.observe(demand)
            self._scores = self._score()
        self._observe_call(step, width, kept, events)

    def close(self):
        super().close()
        self._history = self._scores = None

