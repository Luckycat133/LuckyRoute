from itertools import combinations
import numpy as np
import pytest
from luckyroute.tie_transfer import tie_transfer


def _max_layer_score(counts, cap):
    e = len(counts)
    return max(sum(counts[i] for i in idx) for idx in combinations(range(e), cap))


def test_exhaustive_primary_objective():
    rng = np.random.default_rng(7)
    for _ in range(15):
        n_chunks, layers, experts = 3, 2, 5
        src = rng.integers(0, 12, size=(layers, experts))
        chunks = rng.integers(0, 9, size=(n_chunks, layers, experts))
        caps = [2, 3]
        local = chunks.sum(axis=0)
        for rule in ("prior", "agreement", "signed"):
            sel, _ = tie_transfer(src, chunks, caps, rule=rule)
            for layer in range(layers):
                assert int((sel[layer] * local[layer]).sum()) == _max_layer_score(local[layer], caps[layer])


def test_prior_signs_permit_or_deny_flips_only_at_local_ties():
    src = np.array([[1, 10, 20, 50]])
    chunks = np.array([[[5, 5, 4, 1]], [[5, 5, 3, 2]]])
    sel_prior, dir_prior = tie_transfer(src, chunks, [1], rule="prior")
    sel_agree, dir_agree = tie_transfer(src, chunks, [1], rule="agreement")
    assert dir_prior.tolist() == [1] and dir_agree.tolist() == [0]
    assert sel_prior.tolist() == [[0, 1, 0, 0]]
    assert sel_agree.tolist() == [[1, 0, 0, 0]]


def test_disagreeing_chunks_and_signed_reversal():
    src = np.array([[1, 2, 3, 4]])
    chunks = np.array([[[4, 3, 2, 1]], [[1, 2, 3, 4]]])
    sel_a, dir_a = tie_transfer(src, chunks, [2], rule="agreement")
    sel_s, dir_s = tie_transfer(src, chunks, [2], rule="signed")
    assert dir_a.tolist() == [0] and sel_a.tolist() == [[1, 1, 0, 0]]
    assert dir_s.tolist() == [0] and sel_s.tolist() == [[1, 1, 0, 0]]
    neg_chunks = np.array([[[4, 2, 2, 1]], [[8, 4, 4, 2]]])
    sel_neg, dir_neg = tie_transfer(src, neg_chunks, [2], rule="signed")
    assert dir_neg.tolist() == [-1] and sel_neg.tolist() == [[1, 1, 0, 0]]


def test_integer_overflow_fallback():
    big = 10**12
    src = np.array([[big, big + 1, big + 2, big + 3]])
    chunks = np.array([[[1, 2, 3, 4]], [[2, 4, 6, 8]]]) * big
    sel, direction = tie_transfer(src, chunks, [2], rule="agreement")
    assert sel.tolist() == [[0, 0, 1, 1]] and direction.tolist() == [1]


def test_validation_errors():
    src = np.ones((2, 3), dtype=int)
    chunks = np.ones((2, 2, 3), dtype=int)
    with pytest.raises(ValueError, match="chunks"):
        tie_transfer(src, chunks[:1], [1, 1])
    with pytest.raises(ValueError, match="rule"):
        tie_transfer(src, chunks, [1, 1], rule="invalid")


def test_determinism_all_rules():
    src = np.array([[4, 3, 2, 1], [1, 2, 3, 4]])
    chunks = np.array([[[2, 2, 1, 1], [1, 1, 2, 2]], [[2, 2, 1, 1], [2, 2, 1, 1]]])
    for rule in ("prior", "agreement", "signed"):
        r1 = tie_transfer(src, chunks, [2, 2], rule=rule)
        r2 = tie_transfer(src, chunks, [2, 2], rule=rule)
        assert np.array_equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1])


def test_vetted_transfer_rejects_conflict_and_admits_strong_prior():
    from luckyroute.tie_transfer import vetted_transfer
    from luckyroute.placement_transfer import transfer
    local = np.array([[[0, 1, 1, 0]], [[0, 0, 1, 1]]])
    for good in (True, False):
        source = np.array([[0, 0, 6, 0]]) if good else np.array([[5, 0, 0, 0]])
        # Each fold's leading local ID differs when the shared ID has the highest index.
        rows = local[:, :, [0, 1, 3, 2]]
        source = source[:, [0, 1, 3, 2]]
        chosen, baseline, report = vetted_transfer(source, rows, [1])
        pooled, w, _ = transfer(source, rows, [1])
        np.testing.assert_array_equal(baseline, pooled)
        assert report["pooled_weight"] == w
        assert report["passed"] == good and (report["weight"] > 0) == good
        assert report["chosen_worst_excess"] <= 0
        np.testing.assert_array_equal(chosen, [[False, False, False, True]])
    with pytest.raises(ValueError):
        vetted_transfer(source, rows[:1], [1])


def test_screened_pool_distinguishes_similarity_from_frequency():
    from luckyroute.tie_transfer import screened_pool

    rows = np.array([[[5, 4, 0, 0]], [[5, 4, 0, 0]]], dtype=np.uint8)
    # Coverage 8 vs local 10 and random 4.5. Enough transfer signal.
    chosen, meta = screened_pool([[0, 33, 1, 0]], rows, [1], source_blocks=35, local_blocks=12)
    assert meta["admitted"] and meta["excess_fraction"] == pytest.approx(3.5/5.5)
    np.testing.assert_array_equal(chosen, [[0, 1, 0, 0]])
    chosen, meta = screened_pool([[0, 1, 33, 0]], rows, [1], source_blocks=35, local_blocks=12)
    assert not meta["admitted"] and meta["source_share"] == 0
    np.testing.assert_array_equal(chosen, [[1, 0, 0, 0]])
    _, meta = screened_pool([[0, 1, 33, 0]], rows, [4], source_blocks=35, local_blocks=12)
    assert not meta["admitted"] and meta["excess_fraction"] is None
    with pytest.raises(ValueError, match="block"):
        screened_pool([[0, 1, 33, 0]], rows, [1], source_blocks=32, local_blocks=12)


def test_screened_pool_rejects_exact_half_excess():
    from luckyroute.tie_transfer import screened_pool
    # Uniform cap-one expected hits (8+6+2+0)/4 = 4. Source hits 6.
    mask, meta = screened_pool([[0, 9, 0, 0]], [[[8, 6, 2, 0]]], [1], source_blocks=9, local_blocks=8)
    assert meta["excess_fraction"] == .5 and not meta["admitted"]
    np.testing.assert_array_equal(mask, [[True, False, False, False]])
