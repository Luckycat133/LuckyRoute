"""Observe the loader's eviction priorities after service and price displacements.

Snapshotting reads a private worker's current metadata. It does not pop
heap entries or invoke a hypothetical eviction. It approximates the next
choice under a one-hit admission: future demands and rankings are unknown.
"""

from __future__ import annotations

from functools import wraps
import heapq
import math
import struct

from .pin_runtime import PhysicalAdapter

FRAME = struct.Struct("<B4H")
WIDTH = 4
PREMIUM = 64
RULES = ("fixed", "discount", "reverse", "head", "free")


def snapshot(bank, ids):
    """Return the four weakest non-demanded residents under current priorities."""
    if not bank._use_scratch_lfu():
        raise RuntimeError("expected a scratch LFU bank")
    long_mode = bank._scratch_long_active()
    probation = long_mode and len(bank._prob_set) >= bank._scratch_prob_cap()
    now, decay = bank._clock, bank._active_decay
    if long_mode:
        slow = bank._long_decay()

    def priority(e):
        value = (bank._dual_score_at(e, now, decay, slow) if long_mode
                 else bank._short_score_at(e, now, decay))
        if not math.isfinite(value):
            raise RuntimeError("invalid loader priority")
        return probation and e not in bank._prob_set, value, bank._lru_seq.get(e, 0), e

    eligible = bank.slot_of.keys() - set(ids)
    if len(eligible) < WIDTH:
        raise RuntimeError("insufficient eligible reference residents")
    return int(long_mode) + int(probation), tuple(heapq.nsmallest(WIDTH, eligible, key=priority))


class Observer(PhysicalAdapter):
    """Capture priorities at the same layer visit as the logged victim set."""

    def __init__(self, *args, limits, observe):
        super().__init__(*args, limits=limits, protect=False, observe=self._record)
        self._observer = observe
        self._ranks = {}

    def _ensure(self, method):
        checked = super()._ensure(method)

        @wraps(checked)
        def ensure(bank, ids, **kwargs):
            table = getattr(bank, "_slot_table_mx", None) if self._inside else None
            result = checked(bank, ids, **kwargs)
            if self._inside:
                layer = self._tables[id(table)][1]
                if layer in self._ranks:
                    raise RuntimeError("duplicate priority snapshot")
                self._ranks[layer] = snapshot(bank, ids)
            return result
        return ensure

    def _record(self, step, width, kept, events):
        if len(self._ranks) != len(events):
            raise RuntimeError("incomplete priority snapshots")
        ranks = [self._ranks[i] for i in range(len(events))]
        self._ranks.clear()
        self._observer(step, width, kept, events, ranks)

    def close(self):
        super().close()
        self._ranks.clear()


def decode(raw, n_calls, layers):
    """Decode a separate, call-major stream in verifier layer order."""
    if (type(n_calls) is not int or type(layers) is not int or n_calls <= 0 or layers <= 0
            or len(raw) != n_calls * layers * FRAME.size):
        raise ValueError("unexpected priority stream length")
    out = []
    for flag, *ids in FRAME.iter_unpack(raw):
        if flag > 2 or len(set(ids)) != WIDTH:
            raise ValueError("invalid priority order or mode")
        out.append((flag, tuple(ids)))
    return [out[i:i+layers] for i in range(0, len(out), layers)]


def prices(values, shortlist, survivors, rule):
    """Discount the premium, never the shared count of actual displacements.

    Survivors are the reference residents left after its evictions,
    excluding all demands. Some may already be absent in the candidate.
    Retain their *reference* ranks to make this signal policy-independent.
    """
    if (rule not in RULES or len(shortlist) != WIDTH or len(set(shortlist)) != WIDTH
            or not set(shortlist) <= survivors
            or any(type(e) is not int or not 0 <= e < len(values) for e in survivors)):
        raise ValueError("invalid survivor, shortlist or price rule")
    if rule in ("fixed", "free"):
        return values, PREMIUM if rule == "fixed" else 0
    order = shortlist[::-1] if rule == "reverse" else shortlist
    result = list(values)
    for e in survivors:
        result[e] += PREMIUM
    for i, e in enumerate(order[:1] if rule == "head" else order):
        result[e] = values[e] + i * (PREMIUM // WIDTH)
    return result, 0

