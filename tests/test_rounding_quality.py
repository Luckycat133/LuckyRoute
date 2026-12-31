"""Artifact integrity, pilot reconstruction and paired seed pooling."""
from copy import deepcopy
import json

import numpy as np
import pytest

from benchmarks import rounding_quality as study
from scripts import summarize_rounding as summary


def test_plan_fingerprints_and_tolerance(tmp_path):
    plan = json.loads(study.PLAN.read_text())
    clean = deepcopy(plan)
    plan["objectives"]["mass"]["expected"]["random"] += 4.e-12
    assert study.read_plan(study.PLAN, plan) == clean
    assert plan != clean
    with pytest.raises(ValueError, match="frozen"):
        dest = tmp_path/"plan.json"
        dest.write_text(json.dumps(plan))
        study.read_plan(dest, clean)
    for field in ("expected", "fee"):
        mod = deepcopy(clean)
        mod["objectives"]["mass"][field]["random"] += 1.e-7
        with pytest.raises(ValueError, match="changed"):
            study.read_plan(study.PLAN, mod)
    summary.check_schedule()


def test_paired_spans_not_seed_pseudoreplication():
    template = dict(nll=1., kl=.2, gate_tv=.15, max_gate_tv=.32, top1=100, cold_union=5000)
    rows = [{k: template.copy() for k in study.MODES} for _ in range(16)]
    for row in rows:
        for i in range(3):
            row["protected_"+str(i)].update(nll=i, kl=.2+i*.1,
                                            max_gate_tv=.4+i*.1, cold_union=6000+100*i)
    scores, comparisons = summary.pooled(rows)
    assert scores["protected"]["ppl"] == pytest.approx(np.e)
    assert scores["protected"]["kl"] == pytest.approx(.3)
    assert scores["protected"]["max_gate_tv"] == pytest.approx(.6)
    assert scores["protected"]["cold_union"] == 16*6100
    assert comparisons["protected_vs_independent"]["rel_ppl_pct_ci95"] == [0., 0.]
    with pytest.raises(ValueError):
        summary.pooled([])


def test_deterministic_draws_and_prefix_independence():
    z, g, hot = study.replay.source.read(study.replay.source.ARTIFACT)[0]
    plan = json.loads(study.PLAN.read_text())
    z, g = z[:study.T], g[:study.T]
    new_keys = z.copy()
    new_keys[4::8] = np.roll(new_keys[4::8], 1, axis=-1)
    new_scores = g.copy()
    new_scores[4::8] = np.roll(new_scores[4::8], 1, axis=-1)
    for mode in study.MODES[len(study.CONTROL):]:
        a = study.decide(mode, z, g, hot, plan, 0, 0)
        b = study.decide(mode, new_keys, new_scores, hot, plan, 0, 0)
        before = np.arange(study.T) % study.W < 4
        np.testing.assert_array_equal(a[before], b[before])
        assert a.shape == (study.T, study.K)
        assert np.all(np.diff(np.sort(a, axis=1), axis=1) > 0)
    assert not np.array_equal(a, study.decide(mode, z, g, hot, plan, 1, 0))
