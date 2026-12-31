"""Same-program grading and cross-run identity are separate checks."""
from copy import deepcopy
import sys

import pytest

from scripts import bench_code_checks as study, summarize_code_checks as audit
from test_bench_code import _code_fixture, _hex
from test_summarize_numeric import _engine_counters

A, B, C = study.base.ARMS


def _pair():
    old, halves = _code_fixture()
    new = deepcopy(old)
    new["checks"] = dict(plan_sha256=audit.FROZEN, numpy="2.3.5")
    for run in new["runs"]:
        for row in run["prompts"].values():
            row["extended_outcome"] = row["score"]["outcome"]
    return new, old, halves


def _row(d, mode, task):
    return next(r["prompts"][str(task)] for r in d["runs"]
                if r["mode"] == mode and str(task) in r["prompts"])


def test_only_one_known_assertion_can_change():
    raw = "    "+study.BEFORE+"\n"
    assert study.tests(32, raw) == "    "+study.AFTER+"\n"
    assert study.tests(31, raw) == raw
    for altered in [raw*2, "    "+study.AFTER, raw.replace(".0001", ".0002")]:
        with pytest.raises(ValueError):
            study.tests(32, altered)


def test_same_packaged_bytes_and_no_execution_on_skips(monkeypatch):
    calls = []
    monkeypatch.setattr(study.base.judge, "execute", lambda p: calls.append(p) or "pass")
    monkeypatch.setattr(study.extended_judge, "execute", lambda p: calls.append(p) or "assertion")
    row = dict(prompt="import math\ndef f(n):\n", entry_point="f", test="original")
    text = "def f(n): return n"
    score = study.grade(row, "additional", text, "stop")
    assert score["correct"] and score["extended_outcome"] == "assertion"
    assert calls[0]["tests"] == "original" and calls[1] == dict(calls[0], tests="additional")
    assert score["program_sha256"] == _hex(calls[0]["code"])
    for answer, finish, expected in [(" ", "stop", "empty"), (text, "length", "length")]:
        score = study.grade(row, "additional", answer, finish)
        assert score["extended_outcome"] == score["outcome"] == expected
    assert len(calls) == 2


def test_counts_and_repaired_item_sensitivity():
    new, old, halves = _pair()
    _row(new, C, 32)["extended_outcome"] = "assertion"
    _row(new, B, 3)["extended_outcome"] = "pass"
    _row(new, C, 12)["score"].update(program_sha256=_hex("changed"), visible_sha256=_hex("different"))
    _row(new, C, 12)["extended_outcome"] = "exception"
    _row(new, C, 13)["text_sha16"] = "a"*16
    result = audit.summarize(new, old, halves)
    all_cases = result["all_tasks"]
    assert all_cases["total"]["tasks"] == 492
    assert all_cases["arms"][B]["expanded_only"] == 1
    assert all_cases["arms"][B]["joint"] == 0
    assert all_cases["arms"][C]["joint"] == 162
    assert all_cases["total"]["matched_responses"] == 490
    assert all_cases["total"]["matched_programs"] == 491
    assert all_cases["total"]["rejection_reasons"] == {"assertion": 1, "exception": 1}
    assert all_cases["total"]["matched_previous_passes_rejected"] == 1
    assert all_cases["distinct_tasks_with_rejections"] == 2
    assert all_cases["joint_contrasts"][f"{C}_vs_{B}"] == dict(gains=162, losses=0)
    reduced = result["excluding_repair"]
    assert reduced["total"]["tasks"] == 489 and reduced["total"]["rejected"] == 1
    assert result["repaired_item"][C]["rejected"]


def test_truncations_cannot_match_as_programs():
    new, old, halves = _pair()
    for d in (old, new):
        row = _row(d, C, 3)
        row["score"].update(program_sha256=None, outcome="length", correct=False, truncated=True)
        row["completion_tokens"] = study.base.CAP
        _engine_counters(next(run for run in d["runs"] if run["mode"] == C and "3" in run["prompts"]))
    _row(new, C, 3)["extended_outcome"] = "length"
    results = audit.summarize(new, old, halves)["all_tasks"]["arms"][C]
    assert results["matched_responses"] == 164 and results["matched_programs"] == 163
    _row(new, C, 3)["extended_outcome"] = "pass"
    with pytest.raises(ValueError, match="paired verdict"):
        audit.summarize(new, old, halves)


def test_reject_inconsistent_or_partial_pairs():
    new, old, halves = _pair()
    partial = dict(new, complete=False, runs=new["runs"][:3])
    assert audit.summarize(partial, old, halves, partial=True)["validated_runs"] == 3
    with pytest.raises(ValueError, match="incomplete"):
        audit.summarize(partial, old, halves)
    for key, value in (("extended_outcome", "missing"), ("extended_outcome", "empty"),
                       ("prompt_tokens", 51)):
        bad = deepcopy(new)
        _row(bad, A, 0)[key] = value
        with pytest.raises(ValueError):
            audit.summarize(bad, old, halves)
    changed = _row(new, A, 0)
    changed["score"]["program_sha256"] = _hex("other")
    with pytest.raises(ValueError, match="program bytes"):
        audit.summarize(new, old, halves)


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the macOS grader")
def test_extended_worker_retains_candidate_import_allowlist():
    study.extended_judge.preflight()
    blocked = dict(entry="f", code="import numpy\ndef f(): return 1",
                   tests="def check(c): assert c() == 1")
    assert study.extended_judge.execute(blocked) == "unsupported"
