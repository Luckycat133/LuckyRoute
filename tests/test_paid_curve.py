"""Adversarial load reversals, boundary checks and compact input sufficiency."""
import numpy as np
import pytest

from luckyroute import paid_curve, paid_guard
from scripts import audit_paid_curve as audit


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k", [2, 3])
def test_paid_curve_matches_select_paid_and_jumps(dtype, k):
    rng, n, e, width = np.random.default_rng(7), 4, 5, 4
    resident_cases = [np.zeros(e, dtype=bool), np.ones(e, dtype=bool), np.array([1, 0, 1, 0, 0], dtype=bool)]
    for res in resident_cases:
        for _ in range(15):
            keys = rng.integers(-3, 5, size=(n, e)).astype(dtype)
            scores = rng.choice([0.0, 0.0, 0.1, 0.2, 0.4, 0.8], size=(n, e)).astype(dtype)
            if rng.random() < 0.5:
                scores[:, 0] = scores[:, 1]
            part = paid_curve.partition(keys, scores, res, k, width)
            total = part.total()
            taus = np.unique(np.r_[part.left, np.nextafter(part.left[1:], dtype(0)),
                                  np.nextafter(dtype(1), dtype(0))])
            cold_ids = set(np.flatnonzero(~res).tolist())
            for tau in taus:
                chosen = paid_guard.select_paid(keys, scores, res, k, float(tau), width)
                distinct_cold = len({int(x) for x in chosen.ravel() if int(x) in cold_ids})
                assert int(total.at(tau)) == distinct_cold


def _load_sets(z, g, hot, k, thresholds):
    out = []
    for t in thresholds:
        selections = paid_guard.select_paid(z, g, hot, k, t, len(z))
        out.append(set(selections[~hot[selections]].tolist()))
    steps = paid_curve.partition(z, g, hot, k, len(z)).total()
    assert steps.at(thresholds).tolist() == list(map(len, out))
    return out


@pytest.mark.parametrize("k", [2, 3, 6, 10])
@pytest.mark.parametrize("width", [2, 3, 8, 16])
def test_largest_possible_increase_for_biased_keys(k, width):
    # Reuse one strong cold expert, or lose it and buy k-1 unrelated IDs
    # on every later row before finally buying that expert as well.
    m = k-1
    size = k + 1 + (width-1)*m
    hot = np.arange(size) < k
    x = k
    alpha = .5 + 1/(8*k)
    scores = np.zeros((width, size))
    scores[:, x] = .5
    scores[0, :m] = (1-alpha)/(2*alpha*m)
    for t in range(1, width):
        start = x+1+(t-1)*m
        scores[t, start:start+m] = (1/6 if t == width-1 else .5)/m
    bias = np.zeros(size)
    bias[x] = 1/(12*m)-.5
    low, high = _load_sets(scores+bias, scores, hot, k, [.5, .5+1/(4*k)])
    assert low == {x} and high == set(range(k, size))
    assert len(high)-len(low) == (width-1)*(k-1)


@pytest.mark.parametrize("k", [2, 3, 6])
@pytest.mark.parametrize("width", [2, 4, 8])
def test_sharp_multiplier_without_bias(k, width):
    # Lower IDs precede x on a tie. A very small resident filler
    # keeps the other k-2 selections, without changing either decision.
    size = k+width
    hot = np.arange(size) < k
    scores = np.zeros((width, size))
    scores[:, :k-2] = .001
    scores[0, [k-2, size-1]] = [.4, .6]
    for t in range(1, width):
        scores[t, [k-1+t, size-1]] = .5
    low, high = _load_sets(scores, scores, hot, k, [.5, .65])
    assert low == {size-1}
    assert high == set(range(k, size-1))
    assert len(high) == (width-1)*len(low)


def test_renaming_and_combining_at_equal_boundaries():
    rng = np.random.default_rng(19)
    z = rng.integers(-3, 8, size=(40, 19)).astype(np.float32)
    g = (rng.integers(0, 20, size=z.shape)/20).astype(np.float32)
    hot = np.arange(19) < 8
    g[3] = 0
    raw = audit.compact(z, g, hot)
    packed = audit.restore(*raw)
    full = paid_curve.partition(z, g, hot, audit.K, audit.W)
    small = paid_curve.partition(*packed, audit.K, audit.W)
    assert np.array_equal(full.loads, small.loads) and np.array_equal(full.left, small.left)
    shards = [paid_curve.partition(z[i:i+8], g[i:i+8], hot, audit.K, 8).total()
              for i in range(0, len(z), 8)]
    combo = paid_curve.combine(shards+shards)
    assert np.array_equal(combo.threshold, full.total().threshold)
    assert np.array_equal(combo.loads, 2*full.total().loads)
    assert np.all(np.diff(combo.threshold) > 0) and np.all(np.diff(combo.loads) != 0)
    raw[0][0, :2] = 1
    with pytest.raises(ValueError, match="identity"):
        audit.restore(*raw)


def test_nonmonotone_match_and_opposing_jumps():
    a = paid_curve.Steps(np.array([0., .3, .6, .9]), np.array([5, 1, 4, 1]))
    b = paid_curve.Steps(np.array([0., .6]), np.array([5, 2]))
    assert a.closest(4) == (.6, 4)
    assert a.closest(1) == (.3, 1)
    combined = paid_curve.combine([a, b])
    assert combined.threshold.tolist() == [0., .3, .9]
    assert combined.loads.tolist() == [10, 6, 3]
    for bad in (1., -.3, np.nan):
        with pytest.raises(ValueError):
            combined.at(bad)
    with pytest.raises(ValueError):
        paid_curve.combine([])
    with pytest.raises(ValueError):
        combined.closest(-1)
    with pytest.raises(ValueError):
        paid_curve.partition(np.ones((3, 4)), np.ones((3, 4)), np.ones(4, bool), 2, 2)

