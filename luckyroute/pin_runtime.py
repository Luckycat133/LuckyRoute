"""Optional committed credits and physical eviction protection in an isolated worker.

The ordinary loader already receives selected IDs in row order. Mirror
the recency list on the host from those very IDs. Both experimental arms
collect identical diagnostics. Only the protected arm changes the set of
forbidden victims. Every actual read, copy and slot mapping stays under
the control of the original engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import threading
from typing import NamedTuple

from . import epoch_runtime, pin_metal

FIELDS = ("lookups", "misses", "cold", "pins", "pin_lookups", "pin_misses",
          "missing_at_entry", "victims", "pin_victims")


class Event(NamedTuple):
    ids: tuple
    counters: tuple
    initial: tuple
    victims: tuple


def next_pins(prior, ids, cold, k, kept, cap):
    """Distinct selected cold IDs by decreasing time, then increasing row rank."""
    fresh = (ids[t*k+j] for t in range(kept-1, -1, -1) for j in range(k) if ids[t*k+j] in cold)
    return tuple(dict.fromkeys((*fresh, *prior)))[:cap]


@dataclass(frozen=True, eq=False)
class _Device:
    state: object

    def advance(self, logs, kept, *, xp):
        return _Device(self.state.advance(logs, kept))


class PhysicalAdapter(epoch_runtime.VerifierAdapter):
    """One fixed placement, one stream. Attach only in a private idle worker.

    Every verifier lookup must use the instrumented slot table, once per
    layer, on the owner thread. Independent or deferred lookups outside the
    backbone are unsupported. This is not a general multi-user server hook.
    """

    def __init__(self, runtime, generator, mx, slot_type, *, limits, protect, observe, short=False):
        super().__init__(runtime, generator, mx, carry=True, short=short, observe=self._publish)
        if (not isinstance(limits, (tuple, list)) or len(limits) != len(runtime.limits)
                or type(protect) is not bool or not callable(observe) or not isinstance(slot_type, type)):
            raise ValueError("expected a per-layer pin budget, a policy flag, callback and slot class")
        self._k = runtime.cfg.topk
        if any(type(p) is not int or not 0 <= p <= cap-8*self._k
               for p, cap in zip(limits, runtime.caps)):
            raise ValueError("pin budget must leave room for a full invocation")
        self.limits, self.protect = tuple(limits), protect
        self._callback, self._slot_type = observe, slot_type
        self._cold = tuple(frozenset(i for i, slot in enumerate(mask) if slot < 0)
                           for mask in runtime._logical_slots)
        self._tables = {}
        self._records = {}
        self._resident = {}
        self._active = None
        self._pins = ()

    def start(self):
        cls = self._slot_type
        if any(getattr(getattr(cls, name), "_luckyroute_observer", False)
               for name in ("ensure_ids", "_victim")):
            raise RuntimeError("slot class already has a binding")
        super().start()
        try:
            for name, wrap in (("ensure_ids", self._ensure), ("_victim", self._victim)):
                prior = getattr(cls, name)
                handler = wrap(prior)
                handler._luckyroute_observer = True
                self._bindings.append((cls, name, name in vars(cls), prior, handler))
                setattr(cls, name, handler)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        super().close()
        self._tables.clear()
        self._records.clear()
        self._resident.clear()
        self._pins = ()

    def _gate(self, method):
        @wraps(method)
        def route(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if not self._inside:
                return method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            w, e = self._width, self.rt.n_experts
            if self._snapshot is None:
                self._tables.clear()
                self._records.clear()
                self._resident.clear()
            if (self._owner != threading.get_ident() or lid != len(self._pending)
                    or not 0 <= lid < len(self.limits) or topk != self._k
                    or slot_table is None or id(slot_table) in self._tables
                    or base_bias.shape != (e,) or scores.shape not in ((w*e,), (w, e), (1, w, e))):
                raise RuntimeError("unexpected verifier gate, table or thread")
            if self._snapshot is None:
                self._pins = ((),)*len(self.limits)
                self._snapshot = _Device(pin_metal.PinState.empty(self.limits, e, topk))
            mx = self.mx
            key = (self._owner, route_scale, self.rt.limits[lid])
            if key not in self._params:
                self._params[key] = mx.array(key[1:], dtype=mx.float32)
            logical = self.rt._logical_mask(lid, scores)
            ids, weights, log = self._snapshot.state.route(
                lid, scores.astype(mx.float32).reshape(w, e), base_bias.astype(mx.float32),
                logical, self._params[key], uniform=self.rt.uniform)
            self._tables[id(slot_table)] = (slot_table, lid)
            self._pending.append(log)
            return ids, weights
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
                    or kwargs.get("is_prefill")):
                raise RuntimeError("unmatched, interleaved or duplicate slot access")
            lid = link[1]
            k = self._k
            if (bank.capacity != self.rt.caps[lid] or not isinstance(ids, (tuple, list))
                    or len(ids) != k*self._width
                    or any(type(i) is not int or not 0 <= i < self.rt.n_experts for i in ids)
                    or any(len(set(ids[t:t+k])) != k for t in range(0, len(ids), k))):
                raise RuntimeError("unexpected bank size or ordered expert IDs")
            ordered = tuple(ids)
            pins, needed = frozenset(self._pins[lid]), set(ids)
            before = frozenset(bank.slot_of)
            if lid in self._resident and self._resident[lid] != before:
                raise RuntimeError("resident set changed between verifier invocations")
            initial = () if lid in self._resident else tuple(sorted(before))
            absent = needed - before
            missing_pins = pins - before
            if len(pins | needed) > bank.capacity or (self.protect and missing_pins):
                raise RuntimeError("incoming credit not protected")
            old_hits, old_misses = bank.hits, bank.misses
            victims = []
            self._active = bank, pins, victims
            try:
                slots = method(bank, ids, **kwargs)
            finally:
                self._active = None
            after = frozenset(bank.slot_of)
            if (tuple(ids) != ordered or slots != [bank.slot_of.get(i) for i in ordered]
                    or len(victims) != max(0, len(before)+len(absent)-bank.capacity)
                    or len(set(victims)) != len(victims) or set(victims) - (before - needed)
                    or len(after) > bank.capacity or after != before.difference(victims) | needed
                    or (self.protect and not pins.issubset(bank.slot_of))
                    or bank.misses-old_misses != len(absent)
                    or bank.hits-old_hits != len(needed)-len(absent)):
                raise RuntimeError("slot residency or loader accounting mismatch")
            counters = (len(needed), len(absent), len(needed & self._cold[lid]), len(pins),
                        len(pins & needed), len(pins & absent), len(missing_pins),
                        len(victims), sum(i in pins for i in victims))
            self._resident[lid] = after
            self._records[lid] = Event(ordered, counters, initial, tuple(victims)), bank
            return slots
        return ensure

    def _victim(self, method):
        @wraps(method)
        def victim(bank, protected, *, incoming=None):
            if not self._inside:
                return method(bank, protected, incoming=incoming)
            if (self._owner != threading.get_ident() or self._active is None
                    or self._active[0] is not bank):
                raise RuntimeError("replacement outside the expected ensure call")
            _, pins, victims = self._active
            excluded = protected | pins if self.protect else protected
            chosen = method(bank, excluded, incoming=incoming)
            if chosen in excluded or chosen not in bank.slot_of:
                raise RuntimeError("loader selected an unavailable or protected victim")
            victims.append(chosen)
            return chosen
        return victim

    def _publish(self, step, width, kept):
        try:
            if len(self._records) != len(self.limits):
                raise RuntimeError("missing layer access during verification")
            saved = []
            events = []
            for lid, (prior, cold, limit) in enumerate(zip(self._pins, self._cold, self.limits)):
                event, bank = self._records[lid]
                new = next_pins(prior, event.ids, cold, self._k, kept, limit)
                if self._resident[lid] != bank.slot_of.keys():
                    raise RuntimeError("resident set changed before commit")
                if self.protect and not set(new).issubset(bank.slot_of):
                    raise RuntimeError("committed pin no longer present")
                saved.append(new)
                events.append(event)
            self._pins = tuple(saved)
            self._callback(step, width, kept, events)
        except BaseException:
            self._step = None
            raise
        finally:
            self._tables.clear()
            self._records.clear()

