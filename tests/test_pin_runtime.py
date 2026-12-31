"""Exercise the in-process loader hooks with a synchronous CPU worker."""
from types import SimpleNamespace as Bag

import numpy as np
import pytest

from luckyroute import pin_metal
from luckyroute.omlx_plugin import load_profile_runtime
from luckyroute.pin_runtime import FIELDS, PhysicalAdapter, next_pins
from scripts import capture_epochs as trial


class Sequence:
    uid = 8
    live_depth = None

    def __init__(self):
        self.stats = Bag(cycles=0, accepts=0, copy_accepted=0, rejects=0)


class FakeBank:
    def __init__(self, logical):
        self._slot_table_mx = object()
        self.cold = np.flatnonzero(logical < 0).tolist()
        self.hot = np.flatnonzero(logical >= 0).tolist()
        self.capacity = len(self.hot)
        self.slot_of = {i: j for j, i in enumerate(self.hot)}
        self.hits = self.misses = 0
        self.unsafe = False

    def _victim(self, protected, *, incoming=None):
        if self.unsafe:
            return self.cold[0]
        # Prefer to evict an earlier purchase if the policy permits.
        return next(i for i in self.cold+self.hot if i in self.slot_of and i not in protected)

    def ensure_ids(self, ids, **kwargs):
        for i in dict.fromkeys(ids):
            if i in self.slot_of:
                self.hits += 1
            else:
                self.misses += 1
                v = self._victim(set(ids), incoming=i)
                self.slot_of[i] = self.slot_of.pop(v)
        return [self.slot_of[i] for i in ids]


@pytest.fixture
def env(tmp_path, monkeypatch):
    profile = tmp_path/"p.json"
    profile.write_bytes(trial.plan()[2])
    rt = load_profile_runtime(profile, trial.ARM)
    cache = Bag(end=0)
    cache.size = lambda: cache.end
    banks = [FakeBank(mask) for mask in rt._logical_slots]

    class Device:
        def route(self, lid, scores, bias, logical_slots, params, uniform):
            b = banks[lid]
            rows = [[b.cold[e]]+b.hot[:5] for e in server.order]
            assert uniform and len(rows) == len(scores)
            return np.array(rows, "u4"), None, lid

        def advance(self, logs, kept):
            assert logs == list(range(40))
            return self
    monkeypatch.setattr(pin_metal.PinState, "empty", staticmethod(lambda *a: Device()))

    def backbone(model, inputs, cache, **kwargs):
        # Layer accesses may be deferred, so identify the table, not the
        # layer index that was most recently routed.
        scheduled = []
        for lid, b in enumerate(banks):
            ids, _ = rt.route_speculative_batch_union(
                lid, np.ones(inputs.shape[1]*384), np.zeros(384), None, 6, 1.0, slot_table=b._slot_table_mx)
            scheduled.append((b, ids.ravel().tolist()))
        if server.mismatch:
            banks[0]._slot_table_mx = object()
        for bank, ids in scheduled[::-1]:
            slots = bank.ensure_ids(ids)
            assert slots == [bank.slot_of[i] for i in ids]

    def verify(gen_batch, state, **kwargs):
        width, kept = len(server.order), server.kept
        server._call_backbone_captured(None, np.zeros((1, width)), cache, n_confirmed=1)
        cache.end += kept
        state.stats.cycles += 1
        state.stats.accepts += kept-1
        state.stats.rejects += int(kept < width)
        return width

    server = Bag(uids=[8], prompt_cache=[cache], mismatch=False, _is_greedy=lambda b: True,
                 _run_verify_cycle_chain=verify, _call_backbone_captured=backbone)
    events = []

    def call(seq, order, kept):
        server.order, server.kept = order, kept
        server._run_verify_cycle_chain(server, seq)
        step, width, retained, rows = events[-1]
        assert (step, width, retained, len(rows)) == (seq.stats.cycles-1, len(order), kept, 40)
        assert all(len(event.initial) == (0 if step else b.capacity) for event, b in zip(rows, banks))
        assert all(len(event.victims) == event.counters[7] for event in rows)
        return [dict(zip(FIELDS, event.counters)) for event in rows]

    def attach(protect=True, limits=(2,)*40):
        return PhysicalAdapter(rt, server, np, FakeBank, limits=limits, protect=protect,
                               observe=lambda *a: events.append(a)).start()
    return rt, server, banks, attach, call


@pytest.mark.parametrize("protect", [True, False])
def test_live_protection_shadow_and_discard(env, protect):
    rt, server, banks, attach, call = env
    original = (server._run_verify_cycle_chain, server._call_backbone_captured,
                rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)
    adapter = attach(protect)
    seq = Sequence()
    try:
        with pytest.raises(RuntimeError, match="already"):
            attach()
        # Prefill and other traffic outside a verifier use the original path.
        banks[2].ensure_ids(banks[2].hot[:3])
        assert all(x["pins"] == 0 for x in call(seq, [0, 1], 1))
        assert all(pins == (b.cold[0],) for pins, b in zip(adapter._pins, banks))
        changes = call(seq, [2], 1)
        assert all(x["pin_victims"] == int(not protect) for x in changes)
        assert all((b.cold[0] in b.slot_of) == protect for b in banks)
        checks = call(seq, [0], 1)
        assert all(x["pin_lookups"] == 1 and x["pin_misses"] == int(not protect) for x in checks)
        assert all(x["pins"] == 0 for x in call(Sequence(), [2], 1))
    finally:
        adapter.close()
    assert original == (server._run_verify_cycle_chain, server._call_backbone_captured,
                        rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)


def test_bad_table_budget_and_victim(env):
    _, server, banks, attach, call = env
    with pytest.raises(ValueError):
        attach(limits=(128,)*40)
    adapter = attach()
    try:
        server.mismatch = True
        with pytest.raises(RuntimeError, match="unmatched"):
            call(Sequence(), [2], 1)
    finally:
        adapter.close()
    server.mismatch = False
    adapter = attach()
    try:
        state = Sequence()
        call(state, [0], 1)
        banks[0].unsafe = True
        with pytest.raises(RuntimeError, match="protected victim"):
            call(state, [3], 1)
    finally:
        adapter.close()


def test_host_mirror_order():
    assert next_pins((3, 2, 1), [4, 1, 2, 4, 5, 6], {1, 2, 3, 4, 5, 6}, 2, 2, 4) == (2, 4, 1, 3)
    assert next_pins((3, 2), [1, 2], {1, 2, 3}, 2, 1, 0) == ()


def test_other_mutation_between_invocations(env):
    _, server, banks, attach, call = env
    adapter = attach(protect=False)
    state = Sequence()
    try:
        call(state, [1], 1)
        bank = banks[0]
        bank.ensure_ids([bank.cold[0]])
        with pytest.raises(RuntimeError, match="between verifier"):
            call(state, [0], 1)
        # A fresh request may begin after a failed cycle.
        call(Sequence(), [1], 1)
    finally:
        adapter.close()

