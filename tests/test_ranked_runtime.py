"""Tests for PackedRanks and RankedAdapter in-memory replacement."""
import hashlib
import struct

import numpy as np
import pytest
from test_forecast_runtime import _run
from test_pin_runtime import FakeBank, Sequence, env

from luckyroute import eviction_forecast as forecast
from luckyroute.ranked_runtime import PackedRanks, RankedAdapter


def _make_data():
    rng = np.random.default_rng(11)
    blocks = rng.integers(0, 64, size=(40, 384), dtype=np.uint32)
    table = rng.integers(0, forecast.SCALE + 1, size=560, dtype=np.uint16)
    return blocks, table


def _naive_keys(pr, lid):
    risk = pr._hot if pr._rule == "roster" else pr._table[pr.history.buckets()]
    last = pr.history.last
    return [(int(risk[lid, e]), int(last[lid, e]), e) for e in range(risk.shape[1])]


@pytest.mark.parametrize("rule,ties", [("forecast", False), ("forecast", True), ("roster", False)])
def test_packed_ranks_boundaries_ties_and_reset(rule, ties):
    blocks, table = _make_data()
    hot = np.zeros_like(blocks, dtype=bool)
    hot[:, ::3] = True
    hot[0, :5] = True
    hot[1, -5:] = True
    if ties:
        table.fill(0)
    pr = PackedRanks(blocks, hot, table, rule)
    expected = np.zeros_like(blocks)
    rng = np.random.default_rng(3)
    for step in range(27):
        keys = pr.layer(0)
        naive = _naive_keys(pr, 0)
        assert sorted(range(384), key=keys.__getitem__) == sorted(range(384), key=naive.__getitem__)
        ordered = []
        for lid in range(blocks.shape[0]):
            picks = rng.choice(383, size=12, replace=False).tolist()
            picks[0] = picks[1]
            if step == 0:
                picks.append(383)
            ordered.append(tuple(picks))
            expected[lid, list(set(picks))] += 1
        pr.observe(ordered)
        assert pr._time == step + 1
        assert np.all(pr.history.last[:, 383] == 1)
        np.testing.assert_array_equal(pr.history.count, expected)

    # Saturated count check (8+ bin boundary).
    for _ in range(12):
        pr.observe([[0, 1, 2] for _ in range(blocks.shape[0])])
    keys1 = pr.layer(1)
    naive1 = _naive_keys(pr, 1)
    assert min(range(blocks.shape[1]), key=keys1.__getitem__) == min(
        range(blocks.shape[1]), key=naive1.__getitem__
    )

    # Fresh reset via new PackedRanks instance.
    fresh = PackedRanks(blocks, hot, table, rule)
    assert fresh._time == 0 and fresh._keys is None
    assert np.all(fresh.history.count == 0) and np.all(fresh.history.last == 0)


def test_packed_ranks_validation():
    blocks, table = _make_data()
    hot = np.zeros_like(blocks, dtype=bool)
    with pytest.raises(ValueError, match="560-cell"):
        PackedRanks(blocks, hot, table[:-1], "forecast")
    with pytest.raises(ValueError, match="560-cell"):
        PackedRanks(blocks, hot, np.zeros(560, dtype=np.int64) - 1, "forecast")
    with pytest.raises(ValueError, match="560-cell"):
        PackedRanks(blocks, hot, np.full(560, forecast.SCALE + 1, dtype=np.int64), "forecast")
    with pytest.raises(ValueError, match="560-cell"):
        PackedRanks(blocks, hot, table, "plain")


@pytest.mark.parametrize("rule", ["plain", "roster", "forecast"])
def test_ranked_adapter_cycles_digest_and_cleanup(env, rule):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    seen = []
    original = (server._run_verify_cycle_chain, server._call_backbone_captured,
                rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)
    adapter = RankedAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule=rule, table=table, blocks=blocks, observe=lambda *a: seen.append(a),
    ).start()
    seq = Sequence()
    try:
        for step, (order, kept) in enumerate([([0, 1], 1), ([2], 1), ([3, 4], 2)]):
            _run(server, seq, order, kept, seen)
            ev_step, width, ev_kept, lookups, misses, victims, digest = seen[-1]
            assert (ev_step, width, ev_kept) == (step, len(order), kept)
            assert lookups == 40 * (5+len(order))
            assert misses == victims == 40*len(order)
            assert not adapter._records
            payload = b"".join(struct.pack("<6H", b.cold[e], *b.hot[:5]) for b in banks for e in order)
            assert digest == hashlib.sha256(payload).digest()
            if rule == "plain":
                assert adapter._ranks is None
            else:
                ranks = adapter._ranks
                assert ranks._time == step + 1
                for i, bank in enumerate(banks):
                    assert all(ranks.history.last[i, bank.cold[e]] == step+1 for e in order)
        _run(server, Sequence(), [0], 1, seen)
        assert seen[-1][0] == 0
        if rule != "plain":
            assert adapter._ranks._time == 1
            assert adapter._ranks.history.count[0, banks[0].cold[1]] == 0
    finally:
        adapter.close()
    assert adapter._ranks is None
    assert original == (server._run_verify_cycle_chain, server._call_backbone_captured,
                        rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)


def test_ranked_adapter_errors(env):
    rt, server, _, _, _ = env
    blocks, table = _make_data()
    with pytest.raises(ValueError, match="invalid ranked replacement rule"):
        RankedAdapter(rt, server, np, FakeBank, limits=(2,) * 40,
                      rule="bad", table=table, blocks=blocks, observe=lambda *a: None)
    seen = []
    adapter = RankedAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule="forecast", table=table, blocks=blocks, observe=lambda *a: seen.append(a),
    ).start()
    try:
        server.mismatch = True
        with pytest.raises(RuntimeError, match="bank access"):
            _run(server, Sequence(), [0], 1, seen)
        assert not seen
    finally:
        adapter.close()
