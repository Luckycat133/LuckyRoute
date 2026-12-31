"""Check rerun comparisons without generating any new answers."""
from collections import Counter
import json

import pytest

from scripts import bench_budget as study, summarize_budget as report
from test_summarize_numeric import _engine_counters


def _rerun():
    # Synthesize a repeat where every formerly capped item ends unsuccessfully.
    data = json.loads(study.base.OUTPUT.read_bytes())
    data["runs"] = [row for row in data["runs"] if row["mode"] in study.ARMS]
    manifest = data["manifest"]
    expected = study.controls(study.base.inputs(), study.PLAN)
    manifest["max_tokens"] = expected["max_tokens"]
    manifest["sha256"].update(expected["sha256"])
    for run in data["runs"]:
        for row in run["prompts"].values():
            if row["score"]["truncated"]:
                row["score"] = dict(truncated=False, prediction=None, correct=False)
                row["completion_tokens"] = study.CAP - 1
        _engine_counters(run)
    halves = [json.loads((study.OUTPUT.parent/f"numeric_half_{i}.json").read_bytes()) for i in (0, 1)]
    return data, halves


def test_two_orders_every_question_and_no_source_changes(tmp_path):
    plan = report.read_plan()
    assert plan["max_tokens"] == 896
    assert Counter(tuple(b["order"]) for b in plan["blocks"]) == {
        study.ARMS: 6, study.ARMS[::-1]: 6}
    assert len({q["index"] for b in plan["blocks"] for q in b["items"]}) == 288
    other = tmp_path / study.PLAN.name
    other.write_bytes(study.PLAN.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed plan"):
        report.read_plan(other)


def test_cap_comparison_reuses_scores_but_tracks_all_outcomes():
    data, halves = _rerun()
    stats = report.summarize(data, halves)
    old, new = stats["original"], stats["repeat"]
    assert (new["gains"], new["losses"]) == (1, 6)
    for k in ("correct_per_minute_delta", "wall_ratio", "correct_per_minute_ci", "accuracy_pp_ci"):
        assert old[k] == new[k]
    assert stats["transitions"]["paired"]["correct_cut_to_correct_missing"] == 6
    for arm in study.ARMS:
        n = old["arms"][arm]["truncated"]
        assert new["arms"][arm]["truncated"] == 0
        assert stats["transitions"]["per_policy"][arm]["cut_to_missing"] == n
        assert stats["fingerprints"][arm]["identical_digest"] == 288 - n


def test_resume_one_arm_and_reject_cap_leak():
    data, halves = _rerun()
    data.update(runs=data["runs"][:3], complete=False)
    assert report.summarize(data, halves, partial=True) == dict(complete=False, validated_runs=3)
    with pytest.raises(ValueError, match="incomplete"):
        report.summarize(data, halves)
    data["manifest"]["max_tokens"] = 448
    with pytest.raises(ValueError, match="max_tokens"):
        report.summarize(data, halves, partial=True)


@pytest.mark.parametrize("field,value,message", [
    ("completion_tokens", 897, "invalid measurement"), ("prompt_tokens", 1, "different prompt"),
    ("completion_tokens", 448, "truncated below"),
])
def test_reject_inconsistent_generation(field, value, message):
    data, halves = _rerun()
    run = data["runs"][0]
    data.update(runs=[run], complete=False)
    row = next(iter(run["prompts"].values()))
    if value == 448:
        row["score"] = dict(truncated=True, prediction=None, correct=False)
    row[field] = value
    _engine_counters(run)
    with pytest.raises(ValueError, match=message):
        report.summarize(data, halves, partial=True)
