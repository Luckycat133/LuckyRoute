"""Split/retry invariance, including a failure on the last layer."""
from dataclasses import replace

import numpy as np
import pytest

from luckyroute import committed_routing as routing
from luckyroute.prefix_history import Schedule, select_epochs


def _case(width, precision=np.float32, ties=False, seed=781):
    rng = np.random.default_rng(seed)
    length, layers, experts = 64, 3, 19
    cfg = tuple(Schedule(8+l, 4, .28, width, 3+l, 2*l) for l in range(layers))
    counts = rng.integers(0, 5, size=(layers, experts))
    z = rng.normal(size=(layers, length, experts)).astype(precision)
    if ties:
        z = z.round(0)
    scores = rng.random(size=z.shape).astype(precision)
    return counts, cfg, z, scores


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_matches_unpartitioned_epochs_with_rejections(width, precision, ties):
    counts, cfg, z, g = _case(width, precision, ties)
    gold = [select_epochs(a, b, c, d) for a, b, c, d in zip(z, g, counts, cfg)]
    seq = routing.CommittedSequence(counts, cfg)
    counts[:] = 9
    rng = np.random.default_rng(78)
    attempted = 0
    while seq.position < z.shape[1]:
        start = seq.position
        length = min(int(rng.integers(1, 17)), z.shape[1]-start)
        accepted = 0 if attempted % 6 == 0 else int(rng.integers(1, length+1))
        with seq.begin(length) as call:
            for i, (target, hot, _) in enumerate(gold):
                sl = slice(start, start+length)
                keys, scores = z[i, sl].copy(), g[i, sl].copy()
                keys[accepted:] = rng.normal(size=keys[accepted:].shape)
                scores[accepted:] = rng.random(size=scores[accepted:].shape)
                chosen, masks = call.route(i, keys, scores)
                np.testing.assert_array_equal(chosen[:accepted], target[start:start+accepted])
                np.testing.assert_array_equal(masks[:accepted], hot[np.arange(start, start+accepted)//width])
                keys[:] = scores[:] = np.nan
                chosen[:] = 0
                masks[:] = False
            assert seq.position == start
            assert call.staged_bytes == 2*2*length*sum(c.k for c in cfg)
            call.commit(accepted)
            assert call.staged_bytes == 0
        assert seq.position == start+accepted
        assert seq.state_bytes <= sum(11*19 + c.window*3 for c in cfg)
        attempted += 1
    with pytest.raises(RuntimeError):
        call.commit(0)


def test_failure_rolls_back_all_layers(monkeypatch):
    counts, cfg, z, g = _case(4)
    seq = routing.CommittedSequence(counts, cfg)
    def apply():
        with seq.begin(11) as step:
            for layer in range(len(cfg)):
                step.route(layer, z[layer, :11], g[layer, :11])
            step.commit(11)
    original = routing._commit
    def fail_last(state, config, *args):
        if config == cfg[-1]:
            raise RuntimeError("fault on final layer")
        return original(state, config, *args)
    before = seq._layers
    with monkeypatch.context() as mp:
        mp.setattr(routing, "_commit", fail_last)
        with pytest.raises(RuntimeError, match="final layer"):
            apply()
    assert seq._layers is before and seq.position == 0
    apply()
    assert seq.position == 11
    with seq.begin(5) as call:
        for i in range(len(cfg)):
            actual = call.route(i, z[i, 11:16], g[i, 11:16])
            target = select_epochs(z[i, :16], g[i, :16], counts[i], cfg[i])[0]
            np.testing.assert_array_equal(actual.ids, target[11:])
        call.commit(5)
    assert seq.position == 16


def test_partial_abort_wrong_order_and_bad_layer():
    counts, cfg, z, g = _case(8)
    seq = routing.CommittedSequence(counts, cfg)
    for invalid in (0, -1, 17, True):
        with pytest.raises(ValueError):
            seq.begin(invalid)
    with pytest.raises(ValueError, match="floating"):
        with seq.begin(4) as call:
            with pytest.raises(RuntimeError):
                seq.begin(2)
            with pytest.raises(ValueError):
                call.route(1, z[1, :4], g[1, :4])
            call.route(0, z[0, :4], g[0, :4])
            with pytest.raises(RuntimeError):
                call.commit(2)
            with pytest.raises(ValueError):
                call.commit(True)
            call.route(1, z[1, :4], g[1, :4].astype(np.float64))
    assert seq.position == 0
    with seq.begin(4) as nxt:
        with pytest.raises(RuntimeError):
            call.abort()
        nxt.abort()
    with pytest.raises(ValueError):
        routing.CommittedSequence(counts, (*cfg[:2], replace(cfg[2], width=2)))
    with pytest.raises(ValueError):
        routing.CommittedSequence(counts[:-1], cfg)
