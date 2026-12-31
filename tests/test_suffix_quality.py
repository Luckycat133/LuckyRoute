"""Paired interventions without a model or a Metal device."""
import copy
import json

import numpy as np
import pytest

from benchmarks import suffix_quality as trial, verification_quality as q
from luckyroute import uniform_reuse
from scripts import summarize_suffix as stats


def test_all_controllers_match_their_implementation():
    rng = np.random.default_rng(819)
    hot = rng.permutation(384) < 176
    pen = np.where(hot, 0., rng.uniform(.10, .43, len(hot))).astype("f")
    g = rng.uniform(.01, 1., (8, 384)).astype("f")
    z = g+rng.normal(0, .04, len(hot)).astype("f")
    args = z, g, hot, pen, .3, .235
    for mode, ref in (("prefix", "prefix"), ("parallel", "mass_guard"), ("native", "exact")):
        ids, _ = trial.choose(np, mode, *args)
        np.testing.assert_array_equal(ids, q.route(np, ref, *args))
    ids = trial.choose(np, "uniform", *args)[0]
    np.testing.assert_array_equal(ids, uniform_reuse.select_uniform(z, hot, 6, .41, 8))


@pytest.mark.parametrize("causal,whole", trial.VISIBILITY)
def test_only_full_visibility_sees_the_suffix(causal, whole):
    hot = np.arange(384) < 6
    z = np.zeros((8, 384), np.float32)
    z[:, :5], z[:, 5], z[:, 6] = 3., 1., 1.1
    g = np.ones_like(z)
    backup = z.copy(), g.copy()
    backup[0][-1, 6] = 2.
    backup[1][-1, 6] = 5.
    for mode in (causal, whole):
        args = hot, (~hot)*.41, 1., .235
        x, a = trial.choose(np, mode, z, g, *args)
        y, b = trial.choose(np, mode, *backup, *args)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        assert 6 not in x[0] and 6 in y[-1]
        assert (6 in y[0]) == (mode == whole)
        if mode == causal:
            np.testing.assert_array_equal(x[:-1], y[:-1])


def test_keep_only_the_prescribed_positions():
    data = np.arange(trial.START+trial.STRIDE*trial.SPANS, dtype="<i8")
    pairs = list(trial.pairs(data))
    assert len(pairs) == trial.SPANS
    base, variants = pairs[-1]
    for retained, alt in variants.items():
        cut = trial.PREFIX+retained
        np.testing.assert_array_equal(alt[:cut], base[:cut])
        np.testing.assert_array_equal(alt[cut:], base[cut:]+trial.LENGTH)
    with pytest.raises(ValueError):
        next(trial.pairs(np.zeros_like(data)))


def test_compare_measures_kl_in_original_direction():
    first = trial.Output(np.zeros((64, 3)), np.zeros((40, 64, 6), int), np.zeros((40, 8, 6), int))
    other = copy.deepcopy(first)
    other.logits[59, 1] = np.log(4)
    other.logits[60:, 2] = 100.  # Outside the comparison.
    other.ids[1, 56, 1] = 13
    other.first[8, 2, 0] = 8
    row = trial.compare(np, first, other, 4, 1)
    assert row["top_changes"] == row["logit_changes"] == row["route_changes"] == 1
    assert row["prior_logits_max"] == row["prior_id_changes"] == 0
    assert (row["first_route"], row["first_proposal"]) == (1, 8)
    assert row["kl_sum"] == pytest.approx(np.log(2)-np.log(4)/3)
    assert row["donor_nll"] == pytest.approx(-np.log(2/3))
    assert row["original_nll"] == pytest.approx(np.log(3))
    same = trial.compare(np, first, first, 4, 1)
    assert same["first_route"] == same["first_proposal"] == 40
    data = stats.pool([same, row], 4, np.array([[0, 1], [1, 0]]))
    assert data["first_change_in_recovery"] == 1
    assert data["mean_kl"] == pytest.approx(row["kl_sum"]/8)
    assert data["boundary_nll_difference"] == pytest.approx(-np.log(2)/2)
    for changed in (dict(kl_sum=-1.), dict(first_route=40), dict(top_changes=2), dict(max_abs=0.)):
        with pytest.raises(ValueError):
            stats.check_pair({**row, **changed}, 4)


def test_protocol_inputs_are_distinct_and_frozen():
    data = json.loads(trial.PLAN.read_text())
    assert q.digest(trial.PLAN.read_bytes()) == stats.FROZEN
    assert data["plan"] == trial.plan()
    seen = set()
    for pair in data["inputs"]:
        seen.add(pair["original"])
        for variant in pair["suffixes"].values():
            assert variant["differing"] > 0
            seen.add(variant["digest"])
    assert len(seen) == 3*trial.SPANS
    assert trial.START > 15360+15*8192+512

