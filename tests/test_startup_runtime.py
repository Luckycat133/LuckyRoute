"""Tests for StartupAdapter in-memory startup, forecast, and plain modes."""
import numpy as np
import pytest
from test_forecast_runtime import _run
from test_pin_runtime import FakeBank, Sequence, env

from luckyroute import eviction_forecast as forecast
from luckyroute.startup_runtime import StartupAdapter


def _make_data():
    rng = np.random.default_rng(19)
    blocks = rng.integers(0, 64, size=(40, 384), dtype=np.uint32)
    table = rng.integers(0, forecast.SCALE + 1, size=560, dtype=np.uint16)
    return blocks, table


def test_startup_transition_and_reopen(env):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    seen = []
    rules = []
    original = (server._run_verify_cycle_chain, server._call_backbone_captured,
                rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)
    adapter = StartupAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule="startup", table=table, blocks=blocks,
        observe=lambda *a: seen.append(a),
        on_rule=lambda r: rules.append(r),
    ).start()
    try:
        # Request 0 (warmup): forecast, multi-step
        seq = Sequence()
        for order, kept in [([0, 1], 1), ([2], 1)]:
            _run(server, seq, order, kept, seen)
            assert adapter._ranks is not None
        # Request 1 (scored 1): forecast, multi-step
        seq = Sequence()
        for order, kept in [([0, 1], 1), ([2], 1)]:
            _run(server, seq, order, kept, seen)
            assert adapter._ranks is not None
        # Request 2 (scored 2): forecast, multi-step
        seq = Sequence()
        for order, kept in [([0, 1], 1), ([2], 1)]:
            _run(server, seq, order, kept, seen)
            assert adapter._ranks is not None
        # Request 3 (scored 3): switches once to plain, _ranks stays None
        seq = Sequence()
        for order, kept in [([0, 1], 1), ([2, 3], 2)]:
            _run(server, seq, order, kept, seen)
            assert adapter._ranks is None
        # Request 4: stays plain
        seq = Sequence()
        _run(server, seq, [1], 1, seen)
        assert adapter._ranks is None
        assert rules == ["forecast", "forecast", "forecast", "plain", "plain"]
        assert len(seen) == 9
    finally:
        adapter.close()
    assert adapter._ranks is None
    assert original == (server._run_verify_cycle_chain, server._call_backbone_captured,
                        rt.route_speculative_batch_union, FakeBank.ensure_ids, FakeBank._victim)

    # Reopen adapter and verify fresh state.
    rules.clear()
    seen.clear()
    adapter.start()
    try:
        for _ in range(4):
            _run(server, Sequence(), [0, 1], 1, seen)
        assert rules == ["forecast", "forecast", "forecast", "plain"]
    finally:
        adapter.close()


@pytest.mark.parametrize("mode", ["forecast", "plain"])
def test_startup_stable_modes(env, mode):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    seen = []
    rules = []
    adapter = StartupAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule=mode, table=table, blocks=blocks,
        observe=lambda *a: seen.append(a),
        on_rule=lambda r: rules.append(r),
    ).start()
    try:
        for _ in range(4):
            _run(server, Sequence(), [0, 1], 1, seen)
            if mode == "plain":
                assert adapter._ranks is None
            else:
                assert adapter._ranks is not None
        assert rules == [mode] * 4
    finally:
        adapter.close()


def test_startup_validation_bypass_and_rule_guard(env):
    rt, server, banks, _, _ = env
    blocks, table = _make_data()
    with pytest.raises(ValueError, match="callback"):
        StartupAdapter(rt, server, np, FakeBank, limits=(2,) * 40,
                       rule="startup", table=table, blocks=blocks,
                       observe=lambda *a: None, on_rule=None)
    seen = []
    rules = []
    adapter = StartupAdapter(
        rt, server, np, FakeBank, limits=(2,) * 40,
        rule="startup", table=table, blocks=blocks,
        observe=lambda *a: seen.append(a),
        on_rule=lambda r: rules.append(r),
    ).start()
    try:
        slots = banks[0].ensure_ids([0, 1])
        assert len(slots) == 2
        assert not rules

        # Simulate unexpected rule mutation within a request before _publish.
        seq = Sequence()
        _run(server, seq, [0, 1], 1, seen)
        adapter._rule = "plain"
        with pytest.raises(RuntimeError, match="unexpected active rule change"):
            _run(server, seq, [2], 1, seen)
    finally:
        adapter.close()
