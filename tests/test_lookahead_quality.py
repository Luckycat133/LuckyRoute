from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from benchmarks import lookahead_quality as capture
from luckyroute import prefetch_budget as pf
from scripts import replay_lookahead as replay


def test_sparse_margins_keep_votes_and_clipping():
    ids = np.array([[[1, 0], [4, 3]], [[0, 2], [4, 3]], [[4, 1], [2, 0]], [[1, 4], [3, 0]]])
    gaps = np.array([[[.012, -.1], [4., -3]], [[-.08, -.1], [.25, -4]],
                     [[.04, .15], [-.07, 0]], [[.22, -.10], [.69, -.09]]])
    count, value = capture.compress(ids, gaps, 5, 2)
    assert np.array_equal(count.sum(axis=-1), np.full((2, 2), 4))
    assert count[0, 0].tolist() == [2, 1, 1, 0, 0]
    assert value[0, 0].tolist() == [-8, 1, -10, -128, -128]
    assert value[0, 1].tolist() == [-128, -128, -128, -127, 127]
    assert value[1, 0].tolist() == [-128, 22, -128, -128, 4]
    with pytest.raises(ValueError):
        capture.compress(np.zeros_like(ids), gaps, 5, 2)


def test_permanent_slots_against_enumeration():
    rng = np.random.default_rng(184)
    for _ in range(12):
        x = rng.integers(0, 80, (5, 5))
        for k in range(5):
            cost, slots = replay.best_extra(x, k)
            brute = min((sum(x[np.arange(len(x)), s]), s) for s in product(range(k+1), repeat=len(x))
                        if sum(s) == k)
            assert (cost, tuple(slots)) == brute


def test_cutoff_strict_on_tied_marginal_errors():
    values = np.array([.9, .7, .5, .5, .5, .1, -np.inf])
    right = np.array([True, False, False, False, True, True, False])
    assert replay.threshold(values, right, 20, 10) == .5
    assert replay.threshold(values, right, 30, 10) is None


def test_top_ignores_targets_and_breaks_ties_by_id():
    values = np.array([[.84, .73, .60, .73]])
    possible = np.array([[False, True, False, True]])
    a, labels = replay.top(values, possible, np.array([[True, True, True, False]]))
    b, other = replay.top(values, possible, np.array([[False, False, True, True]]))
    assert np.array_equal(a, b)
    assert a.tolist() == [[.73, .73, -np.inf]]
    assert labels.tolist() == [[True, False, False]] and other.tolist() == [[False, True, False]]


def test_replay_equals_online_reservations():
    rng = np.random.default_rng(841)
    for slots in (1, 3):
        for _ in range(6):
            demand = rng.random((17, 7, 13)) < .14
            scores = rng.integers(1, 4, size=demand[:, 1:].shape)
            possible = rng.random(scores.shape) < .2
            ranked = np.argsort(-np.where(possible, scores, -np.inf), kind="stable", axis=-1)
            values, success = replay.top(scores, possible, demand[:, 1:], slots)
            for rate, cutoff in product((0, 5, 10, 20, 120), (None, 1, 3)):
                b = pf.StagingBudget(slots, Fraction(rate, 100))
                for t, block in enumerate(demand):
                    for layer, need in enumerate(block):
                        ids = []
                        if layer:
                            for i in ranked[t, layer-1, :slots]:
                                if possible[t, layer-1, i] and scores[t, layer-1, i] > (cutoff or -1):
                                    ids.append(i)
                        ticket = b.reserve(ids)
                        b.settle(ticket, np.flatnonzero(need))
                totals = replay.simulate(demand.sum(axis=-1), values, success, rate, cutoff)
                assert totals["covered"] == b.settled.covered
                assert totals["wasted"] == b.settled.wasted
                assert totals["transfers"] == b.settled.total
                assert totals["exposed"] == b.settled.exposed



@pytest.mark.parametrize("start", [False, True])
def test_observer_uses_current_input_with_next_gate_and_preserves_output(monkeypatch, start):
    from types import SimpleNamespace as NS
    q = capture.quality
    for name, value in dict(L=2, E=3, T=2, K=1).items():
        monkeypatch.setattr(capture, name, value)
    monkeypatch.setattr(q, "K", 1)

    class Gate(NS):
        def __contains__(self, key):
            return hasattr(self, key)

    # The current gate favors 2, the next favors 0 except when the
    # first-token exemption is disabled. The second input favors 1.
    first = Gate(weight=np.array([[0.], [0.], [4.]]))
    second = Gate(_config=NS(score_func="sqrtsoftplus", gate_temp=1.),
                  weight=np.array([[4.], [-4.], [0.]]), bias=np.zeros(3),
                  _sink_penalty=np.array([-8., 0., 0.]))
    x = np.array([[[1.], [-1.]]], dtype=np.float32)
    actual = np.array([[[2], [2]]]), object()
    seen = []

    def native(self, gate, inputs, image_mask, sequence_start):
        assert gate is first and inputs is x and sequence_start is start
        return actual

    def route(xp, mode, z, g, hot, pen, scale, tau):
        seen.append(hot)
        return q._order(xp, z, 1)

    monkeypatch.setattr(q.Experiment, "gate", native)
    monkeypatch.setattr(q, "route", route)
    cls = capture.record_into({})
    obs = object.__new__(cls)
    obs.lm = NS(layers=[NS(ffn=NS(gate=first)), NS(ffn=NS(gate=second))])
    obs.gates, obs.length, obs.mx, obs.mode = {id(first): 0, id(second): 1}, 2, np, "exact"
    obs.hot, obs.scales, obs.pen, obs.tau = ["first", "second"], [1, 1], [0, 0], 0.
    obs.hints, obs.actual = [], []
    assert obs.gate(first, x, sequence_start=start) is actual
    assert seen == ["second"]
    assert obs.hints[0][0].ravel().tolist() == [0 if start else 2, 1]
    assert obs.actual[0].ravel().tolist() == [2, 2]

