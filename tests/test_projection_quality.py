"""Plan and cross-policy checks for the fixed-support study."""
import json

import numpy as np
import pytest

from benchmarks import projection_quality as experiment
from scripts import replay_projection as replay, summarize_projection as summary


def test_target_between_ties_and_below_forced_floor():
    trials = np.array([.01, .02, .02, np.inf])
    for target in range(6):
        fit = replay.matched(trials, target)
        assert fit["forced"] == 1
        assert fit["predicted"] == int((trials > fit["fee"]).sum())
        assert fit["predicted"] == (1, 1, 3, 3, 4, 4)[target]
    with pytest.raises(ValueError):
        replay.matched(np.array([np.nan]), 0)


def test_pilot_and_predeclared_pairs(tmp_path):
    plan = replay.read_plan()
    assert list(summary.PAIRS[0]) == plan["primary_pair"]
    assert tuple(plan["modes"]) == replay.MODES
    assert len(set(summary.PAIRS)) == len(summary.PAIRS)
    assert all(a != b and {a, b} <= set(replay.MODES) for a, b in summary.PAIRS)
    limits = experiment.limits(plan)
    assert "tight_gate" not in limits and limits["tight_uniform"] == plan["fixed"]["parallel"]
    assert plan["settings"]["tight"]["forced"] > plan["target"]
    assert plan["settings"]["bounded"]["predicted"] == plan["target"]
    assert plan["settings"]["free"]["predicted"] == plan["target"]
    plan["start"] += 1
    path = tmp_path/"changed.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="plan"):
        replay.read_plan(path)


def test_no_overlap_including_context_and_donor(monkeypatch):
    summary.disjoint()
    for start in (summary.previous.START + replay.T, summary.suffix.START+summary.suffix.LENGTH):
        monkeypatch.setattr(replay, "START", start)
        with pytest.raises(ValueError, match="overlap"):
            summary.disjoint()


def test_selection_independent_of_coefficient_rule_and_suffix():
    z, g, h = replay.source.read(replay.source.ARTIFACT)[2]
    plan = json.loads(replay.PLAN.read_text())
    z, g = z[:32], g[:32]
    suffix = np.arange(len(z)) % replay.W >= 3
    changed, score = z.copy(), g.copy()
    for data in (changed, score):
        data[suffix] = np.roll(data[suffix], 23, -1)
    for base in replay.BASES:
        before = replay.choose(np, base, z, g, h, plan)
        after = replay.choose(np, base, changed, score, h, plan)
        np.testing.assert_array_equal(before[~suffix], after[~suffix])
        for m in ("gate", "uniform"):
            actual = experiment.route(np, base+"_"+m, z, g, h, None, 1., 0., plan=plan, existing={})
            np.testing.assert_array_equal(actual, before)
