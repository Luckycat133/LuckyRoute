"""Audit verifier-only expert-load traces without MLX, a model or a server.

A request consists of a sequence of little-endian (step, width, retained)
records. Each carries one event per layer in layer order. The initial cache
is explicit on the first call. Later occupancies are *reconstructed* from
the ordered IDs and victims, never taken on trust from event counters.
"""
from __future__ import annotations

import hashlib
import struct

import numpy as np

from .pin_runtime import Event, FIELDS

_STEP = struct.Struct("<HBB")
_COUNTS = struct.Struct("<" + "H"*(len(FIELDS)+1))
_VICTIMS = FIELDS.index("victims")


def pack(step, width, kept, events):
    data = bytearray(_STEP.pack(step, width, kept))
    for ids, counters, initial, victims in events:
        data.extend(_COUNTS.pack(*counters, len(initial)))
        items = ids + initial + victims
        data.extend(struct.pack(f"<{len(items)}H", *items))
    return data


def requests(data, counts, *, caps, k, experts):
    """Yield (binary span, calls) per request. Exhaust to reject any tail."""
    pos = 0

    def take(fmt):
        nonlocal pos
        if pos+fmt.size > len(data):
            raise ValueError("truncated slot trace")
        values = fmt.unpack_from(data, pos)
        pos += fmt.size
        return values

    for n in counts:
        if type(n) is not int or not 1 <= n <= 65536:
            raise ValueError("expected a positive call count")
        start = pos
        calls = []
        for t in range(n):
            step, width, kept = take(_STEP)
            if step != t or not 1 <= kept <= width <= 8:
                raise ValueError("invalid step or commit")
            events = []
            for cap in caps:
                raw = take(_COUNTS)
                m, v, d = raw[-1], raw[_VICTIMS], width*k
                if m > (0 if t else cap) or v > min(d, cap):
                    raise ValueError("unexpected initial or victim count")
                items = take(struct.Struct(f"<{d+m+v}H"))
                if max(items) >= experts:
                    raise ValueError("invalid expert ID")
                events.append(Event(items[:d], raw[:-1], items[d:d+m], items[d+m:]))
            calls.append((width, kept, events))
        yield data[start:pos], calls
    if pos != len(data):
        raise ValueError("trailing slot data")


def minimum(demand, initial, caps, pins):
    """Exact unit-cost loads with one simultaneous set per layer per call.

    In addition to the selected set D[t], protect entry pins P[t] through
    service. P[0] is empty and P[t+1] is contained in D[t] union P[t].
    Thus block MIN on that union always finds the pins already resident,
    and never fabricates a fetch. No other traffic occurs between calls.
    Empty slots can be filled before any victim is needed.
    """
    if (not isinstance(demand, np.ndarray) or demand.dtype != np.bool_ or demand.ndim != 3
            or not all(demand.shape) or not isinstance(initial, np.ndarray)
            or initial.dtype != np.bool_ or initial.shape != demand.shape[1:]
            or not isinstance(pins, np.ndarray) or pins.dtype != np.bool_ or pins.shape != demand.shape):
        raise ValueError("expected boolean demand and pins [time, layers, experts] and initial [layers, experts]")
    steps, layers, experts = demand.shape
    caps = np.asarray(caps)
    need = demand | pins
    if (caps.dtype.kind not in "iu" or caps.shape != (layers,) or np.any(caps > experts)
            or np.any(caps < 1) or np.any(initial.sum(1) > caps) or np.any(need.sum(2) > caps)
            or pins[0].any() or np.any(pins[1:] & ~need[:-1])):
        raise ValueError("infeasible capacity or unsupported pin transition")
    caps = caps.astype(np.int64)
    use = np.where(need, np.arange(steps, dtype=np.int32)[:, None, None], steps)
    np.minimum.accumulate(use[::-1], axis=0, out=use[::-1])
    cache = initial.copy()
    loads = np.zeros(layers, dtype=np.int64)
    for t, bundle in enumerate(need):
        misses = (bundle & ~cache).sum(1)
        loads += misses
        evict = misses + cache.sum(1) - caps
        if evict.max() > 0:
            # Later or never requested is cheaper to evict. Protect the
            # full current bundle, including all newly admitted IDs.
            order = np.argsort(np.where(cache & ~bundle, -use[t], 1), axis=1, kind="stable")
            layer, rank = np.nonzero(np.arange(evict.max()) < evict[:, None])
            cache[layer, order[layer, rank]] = False
        cache |= bundle
    return loads


def audit(calls, *, hot, caps, k, limit, protect, budgets=()):
    """Reconstruct every host decision and optionally minimize fixed-trace loads.

    Only physical protection varies along the offline curve. In particular
    smaller budgets do not change any expert lists, tokens or call boundaries.
    """
    if (not isinstance(hot, np.ndarray) or hot.dtype != np.bool_ or hot.ndim != 2
            or len(caps) != len(hot) or any(type(c) is not int or not 1 <= c <= hot.shape[1] for c in caps)
            or type(k) is not int or not 1 <= k <= hot.shape[1] or type(limit) is not int
            or not 0 <= limit <= min(caps) or type(protect) is not bool or not calls
            or any(type(p) is not int or not 0 <= p <= limit for p in budgets)):
        raise ValueError("unexpected physical audit configuration")
    layers, experts = hot.shape
    initial = np.zeros_like(hot)
    shape = (len(calls), layers, experts)
    demand = np.zeros(shape, dtype=bool)
    rank = np.zeros(shape, dtype=np.uint16) if budgets else None
    resident = [set() for _ in caps]
    recent = [[] for _ in caps]
    cold = [set(np.flatnonzero(~row).tolist()) for row in hot]
    totals = np.zeros((layers, len(FIELDS)+1), dtype=np.int64)
    selected, retained = hashlib.sha256(), hashlib.sha256()
    geometry = bytearray()
    for t, (width, kept, events) in enumerate(calls):
        if not 1 <= kept <= width <= 8 or len(events) != layers:
            raise ValueError("invalid verifier geometry")
        geometry.append(16*width+kept)
        rows = np.asarray([x.ids for x in events], dtype="<u2").reshape(layers, width, k).transpose(1, 0, 2)
        selected.update(rows.tobytes())
        retained.update(rows[:kept].tobytes())
        for lid, (ids, counters, start, victims) in enumerate(events):
            cache, history = resident[lid], recent[lid]
            if t == 0:
                cache.update(start)
                initial[lid, list(start)] = True
            if (len(cache) > caps[lid] or (not t and len(cache) != len(start)) or (t and start)
                    or any(len(set(ids[j:j+k])) != k for j in range(0, width*k, k))):
                raise ValueError("non-distinct or unexpected initial cache or selection")
            pins, need, evict = set(history), set(ids), set(victims)
            demand[t, lid, list(need)] = True
            if rank is not None and history:
                rank[t, lid, history] = np.arange(1, len(history)+1)
            missing = need-cache
            if (len(evict) != len(victims) or not evict <= cache-need
                    or len(evict) != max(0, len(cache)+len(missing)-caps[lid])
                    or len(pins | need) > caps[lid]):
                raise ValueError("invalid victim or capacity")
            expected = (len(need), len(missing), len(cold[lid] & need), len(pins),
                        len(pins & need), len(pins & missing), len(pins-cache),
                        len(evict), len(pins & evict))
            if counters != expected:
                raise ValueError("host counters disagree with reconstructed state")
            if protect and (pins-cache or evict & pins):
                raise ValueError("protected pin missing or evicted")
            totals[lid] += expected + (len(cold[lid] & missing),)
            cache.difference_update(evict)
            cache.update(need)
            # Independent forward replay of simultaneous move-to-front
            # updates. A rejected suffix never changes the next credit list.
            for j in range(0, k*kept, k):
                for expert in reversed(ids[j:j+k]):
                    if expert in cold[lid]:
                        if expert in history:
                            history.remove(expert)
                        history.insert(0, expert)
                del history[limit:]
            if protect and not set(history) <= cache:
                raise ValueError("committed credit missing")
    counts = dict(zip(FIELDS+("cold_misses",), totals.T.tolist()))
    counts["compulsory"] = (demand.any(axis=0) & ~initial).sum(1).tolist()
    curve = {}
    lower = np.asarray(counts["compulsory"])
    for p in sorted(set(budgets)):
        opt = minimum(demand, initial, caps, (rank != 0) & (rank <= p))
        if np.any(opt < lower) or ((protect or p == 0) and np.any(opt > counts["misses"])):
            raise ValueError("inconsistent offline minimum")
        curve[str(p)] = opt.tolist()
        lower = opt
    return dict(partition=geometry.hex(), selected=selected.hexdigest(), retained=retained.hexdigest(),
                initial=hashlib.sha256(initial.tobytes()).hexdigest(), counts=counts, minimum=curve)

