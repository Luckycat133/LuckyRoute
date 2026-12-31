"""Rolling eligibility against a scalar last-use rule and arbitrary partitions."""
import itertools

import numpy as np
import pytest

from luckyroute import rolling_reuse as rolling


def reference(native, proposed, horizon, past=()):
    history = list(past)
    output = []
    for x, a in zip(native, proposed):
        selected = []
        for layer, limit in enumerate(horizon):
            recent = {e for row in history[-limit:] for e in row[layer]}
            ids = [e for e in x[layer] if e in a[layer] or e in recent]
            ids.extend(e for e in a[layer] if e not in x[layer])
            selected.append(ids[:x.shape[1]])
        history.append(selected)
        output.append(selected)
    return np.array(output, dtype=native.dtype)


def samples(width=64, seed=867, *, layers=3):
    rng = np.random.default_rng(seed)
    hot = rng.random((layers, 32)).argsort(1) < 15
    keys = rng.random((width, layers, 32))
    native = (-keys).argsort()[:, :, :4]
    proposed = np.argsort(-keys + .32*(~hot), axis=2)[:, :, :4]
    rank = np.take_along_axis(-keys, proposed, axis=2).argsort(2)
    return native, np.take_along_axis(proposed, rank, axis=2), hot


def test_partition_and_rejection_invariance():
    x, a, hot = samples(112)
    h = [7, 12, 34]
    expected = reference(x, a, h)
    past = None
    start = 0
    for kept in itertools.cycle([2, 5, 1, 7, 8, 3]):
        if start == len(x):
            break
        # Choose a new discarded suffix on every call, retaining the same
        # common prefix. Its choices must not refresh the next history.
        end = min(len(x), start+kept)
        width = min(8, len(x)-start)
        ii = list(range(start, end))+list(range(width-(end-start)))
        selected = rolling.recover(x[ii], a[ii], hot, h, past)
        np.testing.assert_array_equal(selected[:end-start], expected[start:end])
        start = end
        past = expected[max(0, start-max(h)):start]


def test_renewal_at_last_eligible_position_refreshes_entire_call():
    hot = np.array([[False, True, True]])
    past = np.array([0, 2, 2, 2, 2, 2, 2])[:, None, None]
    x = np.zeros((8, 1, 1), dtype=int)
    a = np.ones_like(x)
    assert not rolling.recover(x, a, hot, 7, past).any()
    x[0] = a[0] = 2
    assert rolling.recover(x, a, hot, 7, past).ravel().tolist() == [2]+[1]*7
    a[4] = 0
    assert rolling.recover(x, a, hot, 7, past).ravel().tolist() == [2]+[1]*3+[0]*4


def test_history_crop_is_per_layer_shared_acceptance_and_immutable():
    start = rolling.RollingState.empty([7, 9], 1)
    inputs = [np.arange(8, dtype=np.uint32)[:, None]]*2
    assert start.advance(inputs, 0) is start
    first = start.advance(inputs, 6)
    next_state = first.advance(inputs, 4)
    assert next_state.position == 10
    inputs[0][:] = 100
    for ids, n in zip(next_state.history, [7, 9]):
        assert not ids.flags.writeable and ids.ravel().tolist() == (list(range(6))+list(range(4)))[-n:]
    assert first.history[0].ravel().tolist() == list(range(6))
    for invalid in ([inputs[0]], [inputs[0], inputs[1][:4]], [inputs[0], inputs[1].astype(float)]):
        with pytest.raises(ValueError):
            first.advance(invalid, 4)
    assert first.position == 6


@pytest.mark.parametrize("bad", [True, -1, 0, 6, 7., 1025, [7, 8]])
def test_invalid_horizon(bad):
    x, a, hot = samples(4)
    with pytest.raises(ValueError):
        rolling.recover(x, a, hot, bad)


def test_proposals_must_preserve_warm_natives():
    x, a, hot = samples(4)
    assert np.any(x != a)
    with pytest.raises(ValueError):
        rolling.recover(x, a, ~hot, 7)
    with pytest.raises(ValueError):
        rolling.recover(x, a, hot, 7, x[:, :, :2])
    with pytest.raises(ValueError):
        rolling.recover(x, a, hot[:, :2], 7)
    with pytest.raises(ValueError):
        rolling.recover(*samples(9), 7)


def test_device_template_single_word_and_no_early_read():
    src = rolling._source()
    assert "0xFFFFFFFFu" not in src
    relevant = src[src.index("int need = keep;"):]
    assert "atomic_fetch_or_explicit" in relevant
    assert relevant.index("threadgroup_barrier") < relevant.index("atomic_load_explicit")
    assert "bits>>16u" in relevant


@pytest.mark.parametrize("h", [0, 1, 7, 16, 34, 512])
def test_cluster_scan_matches_scalar_last_use(h):
    rng = np.random.default_rng(104)
    keys = rng.integers(0, 10, (512, 27)).astype("f")
    hot = rng.permutation(27) < 12
    native = np.argsort(-keys, axis=1, kind="stable")[:, :6]
    # Exact within-class ties need original ID ordering.
    active = np.argsort(-keys+2.1*(~hot), axis=1, kind="stable")[:, :6]
    eligible = np.zeros_like(keys, dtype=bool)
    np.put_along_axis(eligible, active, True, axis=1)
    proposed = np.argsort(np.where(eligible, -keys, np.inf), axis=1, kind="stable")[:, :6]
    actual = rolling.scan(keys, native, proposed, h)
    expected = (proposed if h == 0 else reference(native[:, None], proposed[:, None], [h])[:, 0, :])
    np.testing.assert_array_equal(actual, expected)


def test_pins_match_real_geometry_without_loading_weights():
    from scripts import replay_rolling as replay
    from scripts.audit_epochs import Call

    x, a, hot = samples(18)
    # These layers are small, so test eligibility directly with h >= 7.
    calls = [Call(x[i:i+8], a[i:i+8], None, None, 5) for i in (0, 5, 10)]
    limits = np.array([7, 9, 11])
    outputs, pins = replay.reroute(calls, hot, limits)
    committed = np.concatenate([ids[:5] for ids in outputs])
    np.testing.assert_array_equal(committed, replay.joined(calls, hot, limits))
    for index in range(len(calls)):
        for layer, h in enumerate(limits):
            window = committed[max(0, 5*index-h):5*index, layer].ravel()
            assert set(np.flatnonzero(pins[index, layer])) == {v for v in window if not hot[layer, v]}
    with pytest.raises(ValueError, match="capacity"):
        replay.horizon(hot)
