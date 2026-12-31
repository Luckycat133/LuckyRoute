from itertools import combinations

import numpy as np
import pytest

from luckyroute.verification import required_cold, rerank_blocks
from scripts.bench_verification import PROFILE, variants


def test_cheaper_prefix_is_not_equivalent_to_full_reuse():
    # Expert 2 is already paid. Its gain over the first-pass substitutes
    # lets us forgo the marginal new request for expert 3 at position 1.
    scores = [[[8, 1, 9, 0], [8, 7, 10, 9], [1, 2, 0, 9]]]
    first = [[[2, 0], [0, 3], [1, 0]]]
    resident = [True, True, False, False]
    assert rerank_blocks(scores, first, resident, "minimum").tolist() == [[[2, 0], [2, 0], [1, 0]]]
    assert rerank_blocks(scores, first, resident, "prefix").tolist() == [[[2, 0], [2, 3], [3, 1]]]


def test_reference_matches_positionwise_exhaustive_oracle():
    rng = np.random.default_rng(91)
    for _ in range(40):
        k = int(rng.integers(1, 5))
        x = rng.integers(-3, 6, size=(3, 5, 6))
        first = np.argsort(rng.random(x.shape), axis=-1)[..., :k]
        hot = rng.random(6) > 0.6
        for policy in ("minimum", "deferred", "budget", "prefix", "full"):
            out = rerank_blocks(x, first, hot, policy)
            if policy != "full":
                np.testing.assert_array_equal(out[:, :3], rerank_blocks(x[:, :3], first[:, :3], hot, policy))
            for keys, proposals, chosen in zip(x, first, out):
                paid = set(np.flatnonzero(hot))
                seen = set()
                credit = 0
                if policy == "full":
                    paid.update(proposals.ravel())
                for row, req, ids in zip(keys, proposals, chosen):
                    if policy == "prefix":
                        paid.update(req)
                    seen.update(req)
                    allowed = paid.union(seen if policy == "deferred" else req)
                    assert len(set(ids)) == k and set(ids) <= allowed
                    floor = row[req].sum() - credit
                    def obj(selection):
                        return (len(set(selection) - paid), -int(row[list(selection)].sum()))
                    oracle = min(obj(s) for s in combinations(allowed, k) if row[list(s)].sum() >= floor)
                    assert obj(ids) == oracle
                    if policy == "budget":
                        credit = row[ids].sum() - floor
                        assert credit >= 0
                    paid.update(ids)


@pytest.mark.parametrize("bad", [[0, 0], [1, 2], [1, -1], [1., 0.]])
def test_malformed_index_rows_fail_before_gather(bad):
    with pytest.raises(ValueError):
        rerank_blocks([[[1, 2]]], [[bad]], [True, False])


def test_benchmark_only_varies_penalties_and_visibility():
    import json
    profiles = json.loads(PROFILE.read_text())["profiles"]
    assert variants(profiles["prefix"]) == profiles
    assert len({tuple(p["caps_050"]) for p in profiles.values()}) == 1
    assert profiles["single"]["deltas"] == profiles["prefix"]["deltas"]
    assert profiles["full"] == dict(profiles["prefix"], causal_batch_union=False)


def test_equal_decimal_sums_can_use_free_experts():
    scores = [[[.1, .1, .4, .1, .1, .4]]]
    hot = [True, True, True, False, False, False]
    assert rerank_blocks(scores, [[[3, 4, 5]]], hot, "minimum").tolist() == [[[2, 0, 1]]]


def test_prefix_budget_carries_only_real_surplus_and_resets_each_block():
    scores = [[[0, 10, 1], [3, 5, 0], [3, 0, 4]], [[3, 0, 4]] * 3]
    first = [[[1], [0], [2]], [[2], [2], [2]]]
    hot = [True, False, False]
    assert rerank_blocks(scores, first, hot, "minimum")[0, :, 0].tolist() == [1, 1, 2]
    assert rerank_blocks(scores, first, hot, "budget")[:, :, 0].tolist() == [[1, 1, 0], [2, 2, 2]]


@pytest.mark.parametrize("prefix", [False, True])
def test_cold_certificate_matches_intersection_of_all_feasible_row_sets(prefix):
    rng = np.random.default_rng(318)
    for k in range(1, 7):
        x = rng.integers(-2, 6, (20, 4, 6))
        first = np.argsort(rng.random(x.shape), axis=-1)[..., :k]
        hot = rng.random(6) > 0.7
        bound = required_cold(x, first, hot, prefix=prefix)
        for row, requests, witness in zip(x, first, bound):
            resident = set(np.flatnonzero(hot))
            forced = set()
            for t, (z, ids) in enumerate(zip(row, requests)):
                visible = resident.union((requests[:t+1] if prefix else requests).ravel())
                feasible = [set(s) for s in combinations(visible, k) if z[list(s)].sum() >= z[ids].sum()]
                forced.update(set.intersection(*feasible) - resident)
            assert set(np.flatnonzero(witness)) == forced


def test_frozen_evidence_reconstructs_policies_and_rejects_uncontrolled_changes():
    import json
    from scripts.bench_verification import frozen_profile, prompt_set

    cfg = frozen_profile()
    profiles = variants(cfg)
    assert profiles == json.loads(PROFILE.read_text())["profiles"]
    assert profiles["uniform"]["deltas"] == [.41] * 40
    assert sum(p.measured for p in prompt_set()) == 8
    for change in (dict(mode="off"), dict(zero_shot_online=True),
                   dict(caps_050=[-1] + [195] * 38 + [271]),
                   dict(deltas=[float("nan")] * 40), dict(deltas=[-1.] * 40)):
        with pytest.raises(ValueError):
            variants(dict(cfg, **change))


def _ranked_row(values, penalty, scales):
    allowed = set(range(len(values)))
    result = []
    for scale in scales:
        idx = min(allowed, key=lambda i: (scale*penalty[i]-values[i], i))
        result.append(idx)
        allowed.remove(idx)
    return result


@pytest.mark.parametrize("uniform", [True, False])
def test_repeating_nondecreasing_scales_matches_hard_prefix_mask(uniform):
    # Small integers exercise many ties without floating-point subtraction.
    rng = np.random.default_rng(1991)
    resident = np.array([True, True, False, False, False, False, False])
    for k in (1, 2, 4, 7):
        x = rng.integers(-3, 10, size=(50, 5, len(resident)))
        penalty = (3 if uniform else rng.integers(0, 6, size=len(resident))) * ~resident
        scales = np.sort(rng.integers(0, 5, size=(*x.shape[:2], k)), axis=-1)
        first = np.empty_like(scales)
        repeated = np.empty_like(scales)
        for i, block in enumerate(x):
            residual = penalty.copy()
            for t, row in enumerate(block):
                first[i, t] = _ranked_row(row, penalty, scales[i, t])
                residual[first[i, t]] = 0
                repeated[i, t] = _ranked_row(row, residual, scales[i, t])
                if uniform:
                    native = set(np.argsort(-row, kind="stable")[:k])
                    cold = set(first[i, t][~resident[first[i, t]]])
                    assert cold <= native and cold <= set(repeated[i, t])
        np.testing.assert_array_equal(repeated, rerank_blocks(x, first, resident))


def test_decreasing_rank_scale_can_admit_an_unrequested_expert():
    row, penalty, scales = [10, 9, 7], np.array([10, 10, 0]), [1, 0]
    first = _ranked_row(row, penalty, scales)
    assert first == [2, 0]
    penalty[first] = 0
    assert _ranked_row(row, penalty, scales) == [0, 1]
    assert rerank_blocks([[row]], [[first]], [False]*3).tolist() == [[[0, 2]]]


@pytest.mark.parametrize("k", [1, 6, 12, 16, 385])
def test_small_k_kernel_matches_stable_order_on_strided_and_masked_rows(k):
    from luckyroute.verification import _ordered_top

    rng = np.random.default_rng(71)
    x = rng.integers(-4, 5, (67, 8, 384)).astype(np.float64)
    x[0] = -np.inf
    x[1, :, 2:] = -np.inf  # The first index may already have won.
    x[2:4, :, :355] = -np.inf
    x[4] = 1.
    original = x.copy()
    for g in (x, x[::-1], x[..., ::-1], x[:, 1::2, :64]):
        expected = np.argsort(-g, kind="stable", axis=-1)[..., :k]
        np.testing.assert_array_equal(_ordered_top(g, k), expected)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("rule", ["minimum", "budget"])
def test_sorted_shortlist_works_with_unsigned_unsorted_ties_and_no_prior_slots(rule):
    x = np.zeros((19, 5, 89))
    x[:, 1:, 7:11] = 1
    first = np.broadcast_to(np.array([10, 7, 4, 9, 2, 8], "u8"), (19, 5, 6))
    for resident in (np.zeros(89, bool), np.arange(89) < 9, np.ones(89, bool)):
        wanted = rerank_blocks(x, first[..., ::-1].astype("i4"), resident, rule)
        got = rerank_blocks(x, first, resident, rule)
        np.testing.assert_array_equal(got, wanted)
        assert got.dtype == np.intp and (np.diff(np.sort(got, axis=2), axis=2)>0).all()


@pytest.mark.parametrize("axis", [-3, -2, -1, 0, 1, 2])
def test_fast_public_topk_handles_arbitrary_axes_nans_and_infinities(axis):
    from luckyroute._safety import safe_topk_indices

    rng = np.random.default_rng(876)
    x = rng.integers(0, 10, size=(9, 3, 127)).astype("f")
    x[0, :, 2:] = np.nan
    x[1, :, :3] = np.inf
    x[2] = -np.inf
    values = np.moveaxis(x, -1, axis)
    clean = np.where(np.isnan(x), -np.inf, x)
    expected = np.moveaxis(np.argsort(-clean, axis=-1, kind="stable")[..., :7], -1, axis)
    out = safe_topk_indices(values, 7, axis=axis)
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.uint32


def test_deferred_proposal_is_eligible_but_still_costs_a_load():
    # At row one, the earlier expert (1) covers a skipped proposal (2).
    # At row two a later request points to expert 3, but expert 2 achieves
    # strictly higher score and has already been proposed. It can be
    # bought, not used for free. The last row demands it again.
    scores = np.array([[[0, 5, 0, 0], [0, 3, 2, 0], [0, 0, 3, 2], [0, 0, 2, 0]]])
    proposals = [[[1], [2], [3], [2]]]
    hot = [True, False, False, False]
    assert rerank_blocks(scores, proposals, hot, "minimum").ravel().tolist() == [1, 1, 3, 2]
    assert rerank_blocks(scores, proposals, hot, "deferred").ravel().tolist() == [1, 1, 2, 2]


@pytest.mark.parametrize("k", [1, 2, 6])
def test_earlier_eligibility_cannot_eliminate_the_online_gap(k):
    from scripts.audit_deferred import example
    assert example(6, k) == dict(n=6, width=13, orders=720, optimum=2, maximum=7, mean="69/20")
