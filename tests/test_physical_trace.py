"""CPU-only pytest tests for physical trace packing, parsing, DP minimum, and audit."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute.pin_runtime import Event
from luckyroute.physical_trace import audit, minimum, pack, requests


def _dp_minimum_layer(demand_t_e, init_e, cap, pins_t_e):
    steps, experts = demand_t_e.shape
    masks = [sum(1 << i for i in range(experts) if mask[i]) for mask in (demand_t_e | pins_t_e)]
    pin_masks = [sum(1 << i for i in range(experts) if mask[i]) for mask in pins_t_e]
    init_mask = sum(1 << i for i in range(experts) if init_e[i])
    dp = {init_mask: 0}
    for t in range(steps):
        need, req_pins = masks[t], pin_masks[t]
        nxt = {}
        for state, cost in dp.items():
            if (state & req_pins) != req_pins:
                continue
            misses = bin(need & ~state).count("1")
            after_load = state | need
            excess = bin(after_load).count("1") - cap
            if excess <= 0:
                nxt[after_load] = min(nxt.get(after_load, 1 << 30), cost + misses)
            else:
                removable = after_load & ~need
                sub = removable
                while True:
                    if bin(sub).count("1") == excess:
                        cand = after_load & ~sub
                        nxt[cand] = min(nxt.get(cand, 1 << 30), cost + misses)
                    if sub == 0:
                        break
                    sub = (sub - 1) & removable
        dp = nxt
    return min(dp.values())


def _counters_for(ids, cache, history, cold_set, victims):
    pins, need, evict = set(history), set(ids), set(victims)
    missing = need - cache
    return (
        len(need),
        len(missing),
        len(cold_set & need),
        len(pins),
        len(pins & need),
        len(pins & missing),
        len(pins - cache),
        len(evict),
        len(pins & evict),
    )


def test_minimum_dp_and_monotonicity():
    rng = np.random.default_rng(7)
    for _ in range(120):
        steps, layers, experts = 6, 2, 5
        caps = [2, 3]
        initial = np.zeros((layers, experts), dtype=bool)
        for l, c in enumerate(caps):
            initial[l, rng.choice(experts, size=rng.integers(0, c + 1), replace=False)] = True
        demand = np.zeros((steps, layers, experts), dtype=bool)
        pins = np.zeros((steps, layers, experts), dtype=bool)
        for t in range(steps):
            for l, c in enumerate(caps):
                d_cnt = int(rng.integers(1, min(c, 2) + 1))
                demand[t, l, rng.choice(experts, size=d_cnt, replace=False)] = True
                if t > 0:
                    avail = np.flatnonzero(demand[t - 1, l] | pins[t - 1, l])
                    p_cnt = int(rng.integers(0, min(len(avail), c - d_cnt) + 1))
                    if p_cnt:
                        pins[t, l, rng.choice(avail, size=p_cnt, replace=False)] = True
        got = minimum(demand, initial, caps, pins)
        no_pins = minimum(demand, initial, caps, np.zeros_like(pins))
        for l, c in enumerate(caps):
            assert got[l] == _dp_minimum_layer(demand[:, l], initial[l], c, pins[:, l])
            assert no_pins[l] == _dp_minimum_layer(demand[:, l], initial[l], c, np.zeros_like(pins[:, l]))
            assert got[l] >= no_pins[l]
        pins_sub = pins.copy()
        if pins_sub.any():
            idx = np.argwhere(pins_sub)[-1]
            pins_sub[tuple(idx)] = False
            assert np.all(minimum(demand, initial, caps, pins_sub) <= got)


def test_minimum_malformed_inputs():
    demand = np.zeros((2, 1, 3), dtype=bool)
    demand[0, 0, 0] = True
    initial = np.zeros((1, 3), dtype=bool)
    pins = np.zeros_like(demand)
    with pytest.raises(ValueError):
        minimum(demand.astype(np.uint8), initial, [2], pins)
    with pytest.raises(ValueError):
        minimum(demand, initial, [0], pins)
    bad_pins = pins.copy()
    bad_pins[1, 0, 2] = True
    with pytest.raises(ValueError):
        minimum(demand, initial, [2], bad_pins)


def test_roundtrip_rejection_victim_and_extra_load():
    # Load two cold IDs, reject the second and request a hot ID.
    # Keeping the *first* ID forces eviction of the one needed last.
    hot = np.array([[True, True, False, False]])
    cold = {2, 3}
    config = dict(caps=[2], k=1, limit=1, hot=hot)
    a = Event((2, 3), _counters_for((2, 3), set(), [], cold, ()), (), ())
    b = Event((1,), _counters_for((1,), {2, 3}, [2], cold, (3,)), (), (3,))
    c = Event((3,), _counters_for((3,), {1, 2}, [2], cold, (1,)), (), (1,))
    raw = bytes(pack(0, 2, 1, [a])+pack(1, 1, 1, [b])+pack(2, 1, 1, [c]))
    spans = list(requests(raw*2, [3, 3], caps=[2], k=1, experts=4))
    assert len(spans) == 2 and spans[0] == spans[1] and spans[0][0] == raw
    report = audit(spans[0][1], **config, protect=True, budgets=[0, 1])
    assert report["counts"]["victims"] == [2]
    assert report["counts"]["misses"] == [4]
    assert report["minimum"] == {"0": [3], "1": [4]}
    assert report["partition"] == "211111"
    # Evicting the first cold ID is legal only in the shadow arm.
    alt = Event((1,), _counters_for((1,), {2, 3}, [2], cold, (2,)), (), (2,))
    shadow = [(2, 1, [a]), (1, 1, [alt])]
    assert audit(shadow, **config, protect=False)["counts"]["pin_victims"] == [1]
    with pytest.raises(ValueError, match="protected pin"):
        audit(shadow, **config, protect=True)
    bad = [(2, 1, [a]), (1, 1, [alt._replace(victims=(1,))])]
    with pytest.raises(ValueError, match="invalid victim"):
        audit(bad, **config, protect=False)


def test_tampering_rejections():
    hot = np.array([[False, False, False]], dtype=bool)
    c0 = _counters_for((0,), set(), [], {0, 1, 2}, ())
    raw = bytes(pack(0, 1, 1, [Event((0,), c0, (), ())]))
    with pytest.raises(ValueError):
        list(requests(raw + b"\x00", [1], caps=[2], k=1, experts=3))
    bad_byte = bytearray(raw)
    bad_byte[-1] = 99
    with pytest.raises(ValueError):
        list(requests(bytes(bad_byte), [1], caps=[2], k=1, experts=3))
    bad_cnt = Event((0,), (1, 0, 1, 0, 0, 0, 0, 0, 0), (), ())
    calls = list(requests(bytes(pack(0, 1, 1, [bad_cnt])), [1], caps=[2], k=1, experts=3))[0][1]
    with pytest.raises(ValueError):
        audit(calls, hot=hot, caps=[2], k=1, limit=1, protect=True)
    with pytest.raises(ValueError, match="truncated"):
        list(requests(raw[:-1], [1], caps=[2], k=1, experts=3))
