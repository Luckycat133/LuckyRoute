"""Frozen schedule and CPU controls of the full-sequence eligibility scan."""
import json

import numpy as np
import pytest

from benchmarks import rolling_quality as trial
from scripts import summarize_rolling as audit


def test_schedule_and_input_constraints(tmp_path, monkeypatch):
    cfg = trial.read_plan()
    assert cfg["primary_pair"] == ["uniform_capacity", "uniform_group"]
    assert min(cfg["horizons"]) == 10 and max(cfg["horizons"]) == 34
    audit.disjoint()
    monkeypatch.setattr(trial, "START", audit.suffix.START)
    with pytest.raises(ValueError):
        audit.disjoint()
    modified = tmp_path/"different.json"
    modified.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        trial.read_plan(modified)


@pytest.mark.parametrize("family", ["uniform", "tv"])
def test_recovery_monotone_on_fixed_keys(family):
    rng = np.random.default_rng(302)
    score = rng.random((128, 45)).astype(np.float32)
    keys = score+rng.random(45).astype(np.float32)*.1
    hot = rng.permutation(45) < 23
    choose = lambda mode: trial.choose(np, mode, keys, score, hot, .235, 13)
    original = choose("exact")
    previous = None
    for rule in trial.RULES:
        decision = choose(f"{family}_{rule}")
        active = trial.mg.membership(decision, len(hot))
        present = np.take_along_axis(active, original, axis=1)
        if previous is not None:
            assert not (previous & ~present).any()
        previous = present
        if rule in ("seven", "capacity", "all"):
            # Check against independent invocations, with a single
            # committed prefix and artificial changes in call width.
            first = choose(f"{family}_first")
            h = {"seven": 7, "capacity": 13, "all": trial.T}[rule]
            stack = None
            for i in range(0, len(first), 5):
                retained = trial.rolling.recover(original[i:i+8, None], first[i:i+8, None],
                                                 hot[None], h, stack)
                np.testing.assert_array_equal(decision[i:i+len(retained)], retained[:, 0])
                stack = decision[max(0, i+5-h):i+5, None]


def test_archive_counts_are_not_serving_loads():
    hot = np.array([[True, True, False]])
    demands = np.array([[[True, False, True]]]*3)
    assert audit.physical(demands, hot, 3) == dict(demands=6, initial=3, lru=1, lfu=1, offline=1)
    with pytest.raises(ValueError):
        audit.physical(demands, hot, 1)


def test_collector_checks_geometry_before_archive(tmp_path):
    collector = trial.Collector(trial.read_plan())
    with pytest.raises(RuntimeError):
        collector.finish(tmp_path/"unfinished.npz", {})
    with pytest.raises(RuntimeError):
        collector(np, "exact", np.ones((1, 1)), None, None, None, None, 0.)
    bad = trial.Collector(trial.read_plan())
    bad.mode, bad.xp = "exact", np
    bad.pending = [(np.ones((1, 2), dtype=bool), False)]*trial.L
    with pytest.raises(RuntimeError, match="order"):
        bad.flush()
