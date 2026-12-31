"""Offline checks of cross-family tie handling, uniform pricing and TV."""
import numpy as np
import pytest

from luckyroute import family_routing as fr, mass_guard as mg


def test_native_boundary_tie_and_original_order():
    z = np.array([[5., 4., 4., 2., 1.]])
    native = np.array([[2, 0]])
    order = fr.ordered_keys(z, native)
    assert np.argsort(-order)[0].tolist() == [0, 2, 1, 3, 4]
    hot = np.array([True, True, False, True, True])
    for mode in fr.MODES:
        got = fr.choose(mode, z, z, native, hot, 0., 0., 1)
        np.testing.assert_array_equal(got, native)
    for ids in ([[1, 1]], [[1, 2]], [[-1, 1]]):
        with pytest.raises(ValueError):
            fr.ordered_keys(z, np.asarray(ids))


def test_penalty_optimal_including_ties_impossible_requests_and_gaps_above_one():
    values = np.array([0., 0., .125, .125, .25, 1.25, np.inf], dtype=np.float32)
    for target in range(len(values) + 1):
        candidates = [0., np.finfo(np.float32).tiny, .125, .25, 1.25]
        counts = [len(values) if d == 0 else int((values > d).sum()) for d in candidates]
        best = min(range(len(counts)), key=lambda j: abs(counts[j] - target))
        assert fr.match_penalty(values, target) == (candidates[best], counts[best])
    assert fr.match_penalty([], 0) == (0., 0)
    with pytest.raises(ValueError):
        fr.match_penalty([np.nan], 0)


def union(ids, hot, width):
    selected = mg.membership(ids, len(hot)).reshape(-1, width, len(hot))
    return selected.any(axis=1) & ~hot


@pytest.mark.parametrize("k", [2, 8, 10])
@pytest.mark.parametrize("resident_count", [0, 3, 14, 24])
def test_crossings_and_common_union(k, resident_count):
    rng = np.random.default_rng(811 + k)
    z = rng.integers(1, 13, size=(32, 24)).astype(np.float32)
    native = np.argpartition(-z, k-1, axis=1)[:, :k]
    hot = rng.permutation(24) < resident_count
    front = mg.frontier(fr.ordered_keys(z, native), z, hot, k)
    thresholds = fr.penalty_thresholds(z, front, hot, 8)
    prev = union(native, hot, 8)
    for d in (0., .25, 1., 1.5, 4., 7., 12.):
        args = z, z, native, hot, .235, d, 8
        first = fr.choose("uniform", *args)
        recovered = fr.choose("uniform_recover", *args)
        # Sort every expert by adjusted key. On inter-class ties prefer hot,
        # then native membership then ID. Zero penalty restores the exact set.
        for i, row in enumerate(z):
            members = set(native[i].tolist())
            expected = sorted(range(len(row)), key=lambda e: (
                -row[e] + (0 if hot[e] else d), not hot[e], e not in members, e))[:k]
            assert set(first[i]) == (set(expected) if d else members)
        hits = union(first, hot, 8)
        assert not np.any(hits & ~prev)
        assert hits.sum() == (len(thresholds) if d == 0. else (thresholds > d).sum())
        np.testing.assert_array_equal(hits, union(recovered, hot, 8))
        prev = hits


@pytest.mark.parametrize("k", [8, 10])
def test_normalized_tv_and_suffix_invariance(k):
    rng = np.random.default_rng(180)
    z, g = rng.normal(size=(32, 40)), rng.random((32, 40))
    hot = rng.permutation(40) < 19
    ids = np.argpartition(-z, k-1, axis=1)[:, :k]

    def normalized(chosen):
        x = mg.membership(chosen, len(hot)) * g
        return x / x.sum(axis=1, keepdims=True)

    union_by_mode = {}
    for mode in fr.MODES:
        routed = fr.choose(mode, z, g, ids, hot, .235, .6, 8)
        idx = np.arange(32)
        idx[5:8] = [22, 1, 19]
        compared = fr.choose(mode, z[idx], g[idx], ids[idx], hot, .235, .6, 8)
        np.testing.assert_array_equal(routed[:5], compared[:5])
        np.testing.assert_array_equal(routed[8:], compared[8:])
        if not mode.startswith("uniform"):
            assert (np.abs(normalized(ids)-normalized(routed)).sum(axis=1)/2).max() <= .235 + 1e-10
        union_by_mode[mode] = union(routed, hot, 8)
    np.testing.assert_array_equal(union_by_mode["parallel_first"], union_by_mode["parallel"])
    assert not np.any(union_by_mode["paid"] & ~union_by_mode["parallel"])
