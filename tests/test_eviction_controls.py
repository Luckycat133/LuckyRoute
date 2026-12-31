from __future__ import annotations

import itertools

import numpy as np
import pytest

from luckyroute import eviction_controls as ec
from luckyroute import eviction_forecast as fc
from luckyroute.pin_runtime import Event


def _brute_force_allocate(saved, adverse, budget, weight):
    saved_arr = np.asarray(saved, dtype=np.int64)
    adverse_arr = np.asarray(adverse, dtype=np.int64)
    n_layers, n_quota = saved_arr.shape
    choices = [range(n_quota) for _ in range(n_layers)]
    best_key = None
    best_vec = None
    for vec in itertools.product(*choices):
        spent = sum(vec)
        if spent > budget:
            continue
        obj_sum = sum(int(saved_arr[l, q]) - weight * int(adverse_arr[l, q]) for l, q in enumerate(vec))
        adv_sum = sum(int(adverse_arr[l, q]) for l, q in enumerate(vec))
        key = (-obj_sum, adv_sum, spent, vec)
        if best_key is None or key < best_key:
            best_key = key
            best_vec = vec
    return best_vec


def test_allocate_exhaustive_dp_and_ties() -> None:
    # Zero budget -> all zeros (2D zero-budget pass).
    assert ec.allocate([[0, 10], [0, 20]], [[0, 1], [0, 2]], budget=0, weight=1) == (0, 0)

    # Single transfer with nonconcave/negative savings.
    saved = [[0, 3, 2, 10], [0, 4, 3, 2]]
    adverse = [[0, 1, 2, 8], [0, 1, 5, 9]]
    budget = 3
    weight = 1
    got = ec.allocate(saved, adverse, budget=budget, weight=weight)
    assert got == _brute_force_allocate(saved, adverse, budget, weight)

    # Adversarial nonconcavity where greedy fails.
    nonconcave_saved = [[0, 5, 5, 14], [0, 4, 4, 4]]
    nonconcave_adverse = [[0, 0, 0, 0], [0, 0, 0, 0]]
    got_nc = ec.allocate(nonconcave_saved, nonconcave_adverse, budget=3, weight=0)
    assert got_nc == (3, 0)

    # Tie-breaking: same objective (10), same adverse (3), same sum(q) (2) -> lex (1, 1) vs (2, 0) fails; use budget=2 with tie_saved having q=2 at 0 vs q=1+1.
    tie_saved = [[0, 5, 5], [0, 5, 5]]
    tie_adverse = [[0, 2, 1], [0, 1, 2]]
    got_tie = ec.allocate(tie_saved, tie_adverse, budget=2, weight=0)
    assert got_tie == _brute_force_allocate(tie_saved, tie_adverse, budget=2, weight=0)

    # True tie at budget=1 with saved [[0, 5, 5], [0, 5, 5]] -> (0, 1) from lexicographic order ((1, 1) costs 2).
    true_tie_saved = [[0, 5, 5], [0, 5, 5]]
    true_tie_adverse = [[0, 0, 0], [0, 0, 0]]
    assert ec.allocate(true_tie_saved, true_tie_adverse, budget=1, weight=0) == (0, 1)

    # Tiny seeded Cartesian-product random DP independent verification.
    rng = np.random.default_rng(20261231)
    for _ in range(25):
        n_layers = int(rng.integers(1, 5))
        n_quota = int(rng.integers(2, 5))
        b = int(rng.integers(0, n_layers * (n_quota - 1) + 1))
        w = int(rng.integers(0, 4))
        s_rand = rng.integers(-5, 15, size=(n_layers, n_quota)).tolist()
        a_rand = rng.integers(0, 6, size=(n_layers, n_quota)).tolist()
        expected = _brute_force_allocate(s_rand, a_rand, b, w)
        actual = ec.allocate(s_rand, a_rand, budget=b, weight=w)
        assert actual == expected


@pytest.mark.parametrize(
    "saved,adverse,budget,weight",
    [
        ([[0, 1.5]], [[0, 1]], 1, 0),
        ([[0, 1]], [[0, -1]], 1, 0),
        ([[0, 1]], [[0, 1]], -1, 0),
        ([[0, 1]], [[0, 1]], 1, -1),
        ([[0, 1]], [[0, 1]], True, 0),
        ([[0, 1]], [[0, 1]], 1, False),
    ],
)
def test_allocate_validation(saved, adverse, budget, weight) -> None:
    with pytest.raises((TypeError, ValueError)):
        ec.allocate(saved, adverse, budget=budget, weight=weight)


def test_fit_adjustments_determinism_and_no_mutation() -> None:
    rng = np.random.default_rng(123)
    s1 = rng.random((6, 2, 4)) < 0.35
    s2 = rng.random((5, 2, 4)) < 0.25
    s1_copy = s1.copy()
    s2_copy = s2.copy()

    out1 = ec.fit_adjustments([s1, s2])
    out2 = ec.fit_adjustments([s1, s2])

    assert np.array_equal(s1, s1_copy)
    assert np.array_equal(s2, s2_copy)

    for key in ("transition", "shuffled", "prior", "shuffled_prior"):
        assert key in out1
        assert out1[key].dtype == np.int16
        assert np.array_equal(out1[key], out2[key])

    assert out1["transition"].shape == (2, 4, 4)
    assert out1["shuffled"].shape == (2, 4, 4)
    assert out1["prior"].shape == (2, 4)
    assert out1["shuffled_prior"].shape == (2, 4)

    # Independent scalar reference on tiny seeded boolean streams of different lengths > 8 (no fc.labels).
    ref_rng = np.random.default_rng(909)
    s_a = ref_rng.random((10, 2, 3)) < 0.35
    s_b = ref_rng.random((12, 2, 3)) < 0.45
    # Force zero exposure for cell (layer=1, expert=2) across both streams.
    s_a[:, 1, 2] = True
    s_b[:, 1, 2] = True
    fitted = ec.fit_adjustments([s_a, s_b])
    horizon = 8
    for l in range(2):
        n_e = 3
        exp_c = [0] * n_e
        ret_c = [0] * n_e
        pe_c = [[0] * n_e for _ in range(n_e)]
        ps_c = [[0] * n_e for _ in range(n_e)]
        for stream in (s_a, s_b):
            n_calls = stream.shape[0]
            for t in range(n_calls):
                end_t = min(n_calls, t + 1 + horizon)
                for e in range(n_e):
                    if not bool(stream[t, l, e]):
                        exp_c[e] += 1
                        if any(bool(stream[k, l, e]) for k in range(t + 1, end_t)):
                            ret_c[e] += 1
                    for u in range(n_e):
                        if bool(stream[t, l, u]):
                            if not bool(stream[t, l, e]):
                                pe_c[u][e] += 1
                                if any(bool(stream[k, l, e]) for k in range(t + 1, end_t)):
                                    ps_c[u][e] += 1
        p_base = [(ret_c[e] + 1.0) / (exp_c[e] + ec.PRIOR_WEIGHT) for e in range(n_e)]
        exp_prior = [
            int(round(max(-ec.PRIOR_CLIP, min(ec.PRIOR_CLIP, ec.PRIOR_SCALE * (p_base[e] - sum(p_base) / n_e)))))
            for e in range(n_e)
        ]
        assert fitted["prior"][l].tolist() == exp_prior
        exp_trans = [[0] * n_e for _ in range(n_e)]
        for u in range(n_e):
            for e in range(n_e):
                if pe_c[u][e] == 0:
                    exp_trans[u][e] = 0
                else:
                    q_ue = (ps_c[u][e] + ec.PAIR_PRIOR_WEIGHT * p_base[e]) / (pe_c[u][e] + ec.PAIR_PRIOR_WEIGHT)
                    raw = ec.DELTA_SCALE * (q_ue - p_base[e])
                    exp_trans[u][e] = int(round(max(-ec.DELTA_CLIP, min(ec.DELTA_CLIP, raw))))
        assert fitted["transition"][l].tolist() == exp_trans
    assert int(fitted["transition"][1, :, 2].max()) == 0
    assert int(fitted["prior"][1, 2]) == -33

    # Fit must reject non-bool, inconsistent shapes, or empty demands.
    with pytest.raises(ValueError):
        ec.fit_adjustments([np.ones((2, 2, 2), dtype=np.int64)])
    with pytest.raises(ValueError):
        ec.fit_adjustments([np.zeros((0, 2, 2), dtype=bool)])
    with pytest.raises(ValueError):
        ec.fit_adjustments([np.zeros((2, 2, 2), dtype=bool), np.zeros((2, 2, 3), dtype=bool)])


def test_adjust_matrix_prior_boundaries_and_passthrough() -> None:
    base = [100, 900, 500, 200]
    matrix = np.zeros((2, 4, 4), dtype=np.int16)
    matrix[1, 0, :] = [200, -400, 0, 100]
    matrix[1, 2, :] = [100, 200, 0, -50]

    # Empty need -> pass-through.
    assert ec.adjust(base, matrix, layer=1, need=[]) == base

    # Matrix average over active rows [0, 2] -> [150, -100, 0, 25], rounded and clipped to [0, 1024].
    adj_mat = ec.adjust(base, matrix, layer=1, need=[0, 2])
    assert isinstance(adj_mat, list)
    assert all(isinstance(x, int) for x in adj_mat)
    assert adj_mat == [250, 800, 500, 225]

    # Prior [L, E] clipping at 0 and 1024.
    prior = np.zeros((2, 4), dtype=np.int16)
    prior[0] = [-500, 500, 0, 0]
    adj_prior = ec.adjust(base, prior, layer=0, need=[0])
    assert adj_prior == [0, 1024, 500, 200]

    # Scalar reference for adjust including histories with non-current target.
    rng = np.random.default_rng(42)
    streams = [
        rng.random((8, 2, 4)) < 0.35,
        rng.random((7, 2, 4)) < 0.45,
    ]
    fitted = ec.fit_adjustments(streams)
    mat = fitted["transition"]
    for layer in range(2):
        for need in ([], [0], [2], [0, 3], [1, 2, 3]):
            got = ec.adjust(base, mat, layer=layer, need=need)
            if not need:
                expected = [int(v) for v in base]
            else:
                idx = sorted(set(need))
                expected = []
                for e_idx in range(4):
                    mean_delta = sum(float(mat[layer, u, e_idx]) for u in idx) / len(idx)
                    val = int(base[e_idx]) + int(round(mean_delta))
                    expected.append(max(0, min(ec.MAX_SCORE, val)))
            assert got == expected


def test_quota_curves_synthetic_shape_and_zero_cap() -> None:
    blocks = np.array([[10, 8, 6, 4], [5, 7, 9, 11]], dtype=np.int64)
    hot = np.zeros_like(blocks, dtype=np.bool_)
    stream = np.zeros((4, 2, 4), dtype=np.bool_)
    stream[0, :, [0, 1]] = True
    stream[1, :, [1, 2]] = True
    stream[2, :, [2, 3]] = True
    stream[3, :, [0, 3]] = True
    original, _ = fc.fit(blocks, hot, [stream])

    expected_victims = ((), (0,), (1,), (2,))
    expected_misses = (0, 1, 1, 1)
    calls = []
    for t in range(stream.shape[0]):
        events = []
        for l in range(stream.shape[1]):
            ids = tuple(int(i) for i in np.flatnonzero(stream[t, l]).tolist())
            victims = expected_victims[t]
            misses = expected_misses[t]
            counters = (len(ids), misses, len(ids), 0, 0, 0, 0, len(victims), 0)
            initial = (0, 1) if t == 0 else ()
            events.append(Event(ids=ids, counters=counters, initial=initial, victims=victims))
        calls.append((t, t, events))

    config = {"caps": [2, 2], "hot": hot}
    saved, adverse = ec.quota_curves(calls, config, blocks, original, limit=2, premium=64)
    assert saved.shape == (2, 3)
    assert adverse.shape == (2, 3)
    assert np.all(saved[:, 0] == 0)
    assert np.all(adverse[:, 0] == 0)
    # Adverse incurred if initially {0, 1} reference asks {2} evicts {0}, cap=2.
    # Force high forecast for 0 and zero forecast for 1 via fc.History(...).buckets index.
    blocks = np.array([[10, 5, 1]], dtype=np.int64)
    hot = np.zeros_like(blocks, dtype=np.bool_)
    hist = fc.History(blocks, hot)
    buckets = hist.buckets()[0]
    adv_stream = np.zeros((2, 1, 3), dtype=bool)
    adv_stream[0, 0, 2] = True
    adv_stream[1, 0, 1] = True
    original, _ = fc.fit(blocks, hot, [adv_stream])
    original = np.zeros_like(original)
    original[int(buckets[0])] = 900

    calls = [
        (0, 0, [Event(ids=(2,), counters=(1, 1, 1, 0, 0, 0, 0, 1, 0), initial=(0, 1), victims=(0,))]),
        (1, 1, [Event(ids=(1,), counters=(1, 0, 1, 0, 0, 0, 0, 0, 0), initial=(), victims=())]),
    ]
    config = {"caps": [2], "hot": hot}
    saved, adverse = ec.quota_curves(calls, config, blocks, original, limit=1, premium=64)
    assert saved.shape == (1, 2)
    assert adverse.shape == (1, 2)
    assert int(saved[0, 0]) == 0
    assert int(adverse[0, 0]) == 0
    assert int(adverse[0, 1]) > 0
    assert int(saved[0, 1]) < 0

    # quota_curves rejects non-integer, negative limits/premium, or wrong layer count.
    with pytest.raises(ValueError):
        ec.quota_curves(calls, config, blocks, original, limit=-1, premium=64)
    with pytest.raises(ValueError):
        ec.quota_curves(calls, config, blocks, original, limit=1, premium=-1)
    with pytest.raises(ValueError):
        ec.quota_curves(calls, config, blocks, original, limit=1.5, premium=64)  # type: ignore[arg-type]
    bad_calls = [(0, 0, [])]
    with pytest.raises(ValueError):
        ec.quota_curves(bad_calls, config, blocks, original, limit=1, premium=64)
