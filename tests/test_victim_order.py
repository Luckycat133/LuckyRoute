from types import SimpleNamespace

from test_pin_runtime import FakeBank, Sequence, env
import numpy as np
from scripts import bench_victim_order as study, summarize_victim_order as summary
from luckyroute.pin_runtime import Event
import pytest

from luckyroute import victim_order as v


def _bank(long_active=True, prob_cap=3, prob_set=None, lru_seq=None, dual_fn=None, short_fn=None):
    return SimpleNamespace(
        slot_of={i: i for i in range(9)},
        _lru_seq=dict(lru_seq or {}),
        _clock=77,
        _active_decay=0.2,
        _long_decay=lambda: 0.1,
        _prob_set=set(prob_set or set()),
        _use_scratch_lfu=lambda: True,
        _scratch_long_active=lambda: long_active,
        _scratch_prob_cap=lambda: prob_cap,
        _dual_score_at=dual_fn or (lambda e, now, ds, dl: float(e)),
        _short_score_at=short_fn or (lambda e, now, ds: float(e)),
        _victim=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no _victim")),
    )


def test_snapshot_short_and_tie_break():
    b = _bank(long_active=False, lru_seq={1: 9, 2: 4, 3: 4}, short_fn=lambda e, n, ds: 1.0 if e in (1, 2, 3) else 5.0)
    flag, ids = v.snapshot(b, [0, 0, 8])
    assert flag == 0 and ids == (2, 3, 1, 4)


def test_snapshot_long_and_prob_cap_flag2():
    b = _bank(prob_set={1, 2, 3, 5}, prob_cap=3, lru_seq={1: 1, 2: 2, 3: 3, 5: 4, 6: 0})
    flag, ids = v.snapshot(b, [0, 7, 8])
    assert flag == 2 and ids == (1, 2, 3, 5)
    assert v.snapshot(b, [0, 1, 2]) == (2, (3, 5, 4, 6))
    assert b._prob_set == {1, 2, 3, 5} and len(b.slot_of) == 9


def test_snapshot_long_flag1_and_errors():
    b = _bank(prob_set={1, 2}, prob_cap=3)
    assert v.snapshot(b, [0])[0] == 1
    b_off = _bank()
    b_off._use_scratch_lfu = lambda: False
    with pytest.raises(RuntimeError):
        v.snapshot(b_off, [])
    with pytest.raises(RuntimeError):
        v.snapshot(b, [0, 1, 2, 3, 4, 5])


def test_prices_rules_and_mutation():
    vals = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    orig = list(vals)
    sl = [1, 2, 3, 4]
    surv = {1, 2, 3, 4, 5}
    nv, prem = v.prices(vals, sl, surv, "fixed")
    assert prem == 64 and nv == vals and vals == orig
    nv, prem = v.prices(vals, sl, surv, "discount")
    assert prem == 0 and nv == [10, 20, 46, 72, 98, 124, 70, 80, 90]
    nv, prem = v.prices(vals, sl, surv, "reverse")
    assert prem == 0 and nv == [10, 68, 62, 56, 50, 124, 70, 80, 90]
    nv, prem = v.prices(vals, sl, surv, "head")
    assert prem == 0 and nv == [10, 20, 94, 104, 114, 124, 70, 80, 90]
    nv, prem = v.prices(vals, sl, surv, "free")
    assert prem == 0 and nv == vals == orig
    for bad_sl in ([1, 1, 2, 3], [1, 2, 3, 8]):
        with pytest.raises(ValueError):
            v.prices(vals, bad_sl, surv, "fixed")
    with pytest.raises(ValueError):
        v.prices(vals, sl, surv, "nope")


def test_frame_decode_and_rejections():
    assert v.FRAME.size == 9
    row = v.FRAME.pack(1, 1, 2, 3, 4) + v.FRAME.pack(2, 5, 6, 7, 8)
    out = v.decode(row, 2, 1)
    assert out == [[(1, (1, 2, 3, 4))], [(2, (5, 6, 7, 8))]]
    with pytest.raises(ValueError):
        v.decode(row[:-1], 2, 1)
    with pytest.raises(ValueError):
        v.decode(v.FRAME.pack(3, 1, 2, 3, 4), 1, 1)
    with pytest.raises(ValueError):
        v.decode(v.FRAME.pack(0, 1, 1, 2, 3), 1, 1)


def test_plan_disjoint_and_frame_splits():
    groups, pilot, excluded = study.design()
    ids = [i for g in groups for i in g]+pilot
    assert len(groups) == 3 and len(ids) == len(set(ids)) == 23
    assert not set(ids).intersection(excluded)
    assert len(study.read_plan(pilot=True)["blocks"][0]["items"]) == 2
    assert len(study.read_plan()["blocks"]) == 3
    record = v.FRAME.pack(0, 1, 2, 3, 4)
    assert study.split_frames(record*6, [1, 2], 2) == [record*2, record*4]
    with pytest.raises(ValueError):
        study.split_frames(record*5, [1, 2], 2)


def test_private_observer_leaves_decisions_and_hooks_intact(env):
    rt, server, banks, _, _ = env
    for bank in banks:
        params = vars(_bank(long_active=False))
        for key in ("slot_of", "_victim"):
            del params[key]
        vars(bank).update(params)
    records = []
    original = (FakeBank._victim, FakeBank.ensure_ids)
    adapter = v.Observer(rt, server, np, FakeBank, limits=(2,)*40, observe=lambda *a: records.append(a))
    sequence = Sequence()
    adapter.start()
    try:
        for order in ([0, 1], [2]):
            server.order, server.kept = order, 1
            server._run_verify_cycle_chain(server, sequence)
            _, _, _, events, rows = records[-1]
            for b, e, (flag, ids) in zip(banks, events, rows):
                assert not flag and list(ids) == sorted(b.slot_of.keys() - set(e.ids))[:4]
                assert set(ids).isdisjoint(e.victims)
            assert not adapter._ranks
        assert len(records) == 2
    finally:
        adapter.close()
    assert (FakeBank._victim, FakeBank.ensure_ids) == original


def test_short_lived_displacement_returns_its_unit():
    # Start 0..4. Reference drops 0 and later 1. The discount spares
    # 0 in exchange for 1. On the return of 0 both caches coincide.
    config = dict(caps=[5], hot=np.array([[True, False, False, False, False, False]]))
    blocks = np.array([[6, 5, 4, 3, 2, 1]])
    prices = np.zeros(560, dtype=int)
    prices[280:] = 32
    calls = [(1, 1, [Event((5,), (1, 1), tuple(range(5)), (0,))]),
             (1, 1, [Event((0,), (1, 1), (), (1,))])]
    ranks = [[(0, (1, 2, 3, 4))], [(0, (2, 3, 4, 5))]]
    report = summary.replay(calls, ranks, config, blocks, prices, 1)
    assert report["reference"] == 2
    assert report["policies"]["fixed"]["misses"] == 2
    discounted = report["policies"]["discount"]
    assert discounted["misses"] == 1
    assert discounted["released"] == discounted["within_two"] == discounted["area"] == 1
    assert discounted["peak"] == 1 and discounted["remaining"] == 0
    clamped = summary.replay(calls, ranks, config, blocks, prices, 0)
    assert all(row["misses"] == 2 for row in clamped["policies"].values())
    with pytest.raises(ValueError, match="survivor"):
        summary.replay(calls, [[(0, (0, 2, 3, 4))], ranks[-1]], config, blocks, prices, 1)



def test_discount_truncation_and_adverse_second_call():
    config = dict(caps=[5], hot=np.array([[True, False, False, False, False, False]]))
    blocks = np.array([[6, 5, 4, 3, 2, 1]])
    prices = np.zeros(560, dtype=int)
    prices[280:] = 32
    calls = [(1, 1, [Event((5,), (1, 1), tuple(range(5)), (0,))]),
             (1, 1, [Event((0,), (1, 1), (), (1,))])]
    ranks = [[(0, (1, 2, 3, 4))], [(0, (2, 3, 4, 5))]]

    # (a) truncate replay after first visit: area=1, remaining=1, no miss delta
    trunc = summary.replay(calls[:1], ranks[:1], config, blocks, prices, 1)
    assert trunc["reference"] == trunc["policies"]["fixed"]["misses"] == trunc["policies"]["discount"]["misses"]
    disc_a = trunc["policies"]["discount"]
    assert disc_a["area"] == 1 and disc_a["remaining"] == 1

    # (b) second call demands ID 1 not 0 so reference HITS and has NO victim
    calls_b = [(1, 1, [Event((5,), (1, 1), tuple(range(5)), (0,))]),
               (1, 1, [Event((1,), (1, 0), (), ())])]
    report_b = summary.replay(calls_b, ranks, config, blocks, prices, 1)
    assert report_b["reference"] == 1
    disc_b = report_b["policies"]["discount"]
    assert disc_b["saved"] == -1
    assert disc_b["area"] == 1
    assert disc_b["unfavorable"] == 1
    assert disc_b["remaining"] == 0
    assert disc_b["released"] == 0
    assert disc_b["worst_interval"] == 1

    # (c) mutate only the second shortlist to include a demanded expert to verify rejection
    with pytest.raises(ValueError, match="survivor"):
        summary.replay(calls_b, [ranks[0], [(0, (1, 2, 3, 4))]], config, blocks, prices, 1)


def test_observer_retains_original_table_and_snapshots_post_admission(monkeypatch):
    original_table = object()
    replacement_table = object()
    bank = _bank(long_active=False)
    bank._slot_table_mx = original_table

    records = []
    observer = v.Observer.__new__(v.Observer)
    observer._inside = True
    observer._tables = {id(original_table): (original_table, 0)}
    observer._ranks = {}
    observer._observer = lambda *args: records.append(args)

    def fake_parent_ensure(self, method):
        def ensure(b, ids, **kwargs):
            b._slot_table_mx = replacement_table
            b._clock = 99
            b.slot_of = {i: i for i in range(6)}
            return [b.slot_of[i] for i in ids]
        return ensure

    monkeypatch.setattr(v.PhysicalAdapter, "_ensure", fake_parent_ensure)
    wrapped = observer._ensure(lambda b, ids, **kwargs: ids)
    result = wrapped(bank, [0, 1])

    assert result == [0, 1]
    assert bank._slot_table_mx is replacement_table
    assert 0 in observer._ranks
    flag, ids = observer._ranks[0]
    assert flag == 0
    assert set(ids).isdisjoint({0, 1})
    assert len(ids) == 4

