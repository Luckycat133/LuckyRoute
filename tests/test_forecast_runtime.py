"""Tests for ForecastAdapter in-memory forecast, roster, and plain modes."""
import numpy as np
import pytest
from test_pin_runtime import FakeBank, Sequence, env

from luckyroute import eviction_forecast as forecast
from luckyroute.forecast_runtime import ForecastAdapter


def _make_data():
    rng = np.random.default_rng(7)
    blocks = rng.integers(0, 50, size=(40, 384), dtype=np.uint32)
    table = rng.integers(0, forecast.SCALE + 1, size=560, dtype=np.uint16)
    return blocks, table


def _run(server, seq, order, kept, seen):
    server.order, server.kept = order, kept
    server._run_verify_cycle_chain(server, seq)
    return seen[-1]


@pytest.mark.parametrize("rule", ["plain", "forecast", "roster"])
def test_rules_history_reset_and_cleanup(env, rule):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    seen = []
    original = (server._run_verify_cycle_chain, server._call_backbone_captured,
                rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)
    adapter = ForecastAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule=rule, table=table, blocks=blocks, observe=lambda *a: seen.append(a),
    ).start()
    seq = Sequence()
    try:
        assert adapter._history is None and adapter._scores is None
        step0, _, _, rows0 = _run(server, seq, [0, 1], 1, seen)
        assert step0 == 0 and len(rows0) == 40
        if rule == "plain":
            assert adapter._history is None and adapter._scores is None
        else:
            assert adapter._history is not None
            if rule == "roster":
                assert np.array_equal(adapter._scores, adapter._mask)
            else:
                assert adapter._scores.shape == blocks.shape
            initial = forecast.History(blocks, adapter._mask)
            scores = adapter._mask if rule == "roster" else table[initial.buckets()]
            for lid, (ev, bank) in enumerate(zip(rows0, banks)):
                eligible = set(ev.initial) - set(ev.ids)
                expected = sorted(eligible, key=lambda e: (scores[lid, e], e))[:2]
                assert tuple(expected) == ev.victims
                assert adapter._history.last[lid, bank.cold[1]] == 1  # dropped but read
        step, _, _, rows = _run(server, seq, [2], 1, seen)
        assert step == 1 and len(rows) == 40
        if rule == "plain":
            assert adapter._history is None
        else:
            for lid, ev in enumerate(rows):
                assert adapter._history.last[lid, banks[lid].cold[1]] == 1
                assert np.all(adapter._history.last[lid, list(ev.ids)] == step + 1)
        # Reset across requests.
        _run(server, Sequence(), [3], 1, seen)
        if rule == "plain":
            assert adapter._history is None
        else:
            assert adapter._history._time == 1
            assert not any(adapter._history.count[i, b.cold[1]] for i, b in enumerate(banks))
    finally:
        adapter.close()
    assert adapter._history is None and adapter._scores is None
    assert original == (server._run_verify_cycle_chain, server._call_backbone_captured,
                        rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)


def test_validation_and_eligible_victim_errors(env):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    with pytest.raises(ValueError, match="replacement rule"):
        ForecastAdapter(rt, server, np, FakeBank, limits=(2,) * 40,
                        rule="bad", table=table, blocks=blocks, observe=lambda *a: None)
    bad_table = np.zeros(559, dtype=np.uint16)
    with pytest.raises(ValueError, match="560-cell"):
        ForecastAdapter(rt, server, np, FakeBank, limits=(2,) * 40,
                        rule="forecast", table=bad_table, blocks=blocks, observe=lambda *a: None)
    banks[0].unsafe = True
    seen = []
    adapter = ForecastAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule="forecast", table=table, blocks=blocks, observe=lambda *a: seen.append(a),
    ).start()
    try:
        with pytest.raises(RuntimeError, match="did not honor"):
            _run(server, Sequence(), [0], 1, seen)
        assert not seen
    finally:
        adapter.close()
