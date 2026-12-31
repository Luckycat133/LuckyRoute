import hashlib

import pytest

from scripts import bench_code as study, bench_counterbalanced as balanced, bench_numeric as numeric
from scripts.summarize_code import read_plan, summarize
from test_summarize_numeric import _engine_counters, _make_half

A, B, C = study.ARMS


def _hex(tag):
    return hashlib.sha256(tag.encode()).hexdigest()


def _code_fixture():
    halves = [_make_half(phase) for phase in (0, 1)]
    ref = halves[0]["manifest"]
    manifest = study.controls(balanced.inputs(), study.PLAN)
    manifest["sha256"].update(ref["sha256"])
    manifest.update(versions=ref["versions"], hardware=ref["hardware"], grader_python="3.11.7")
    plan = read_plan(study.PLAN)
    runs = []
    for i, block in enumerate(plan["blocks"]):
        for mode in block["order"]:
            prompts = {}
            for item in block["items"]:
                ok = mode == C
                prompts[str(item["index"])] = {
                    "measured": True, "completion_tokens": 16, "prompt_tokens": 50,
                    "total_s": 1.0 if mode == C else 1.5, "ttft_ms": 200.0, "server_tok_s": 25.0,
                    "text_sha16": "0" * 16, "moe_misses": 10, "ssd_mb_read": 188.0,
                    "score": {
                        "truncated": False, "correct": ok,
                        "outcome": "pass" if ok else "assertion",
                        "visible_sha256": _hex(f"vis:{i}:{mode}:{item['index']}"),
                        "program_sha256": _hex(f"prg:{i}:{mode}:{item['index']}"),
                    },
                }
            runs.append(_engine_counters(dict(block=i, mode=mode, profile_verified=True,
                                              guard_tier=numeric.GUARD, prompts=prompts)))
    return dict(complete=True, runs=runs, manifest=manifest), halves


def test_all_tasks_and_paired_cluster_denominators():
    data, halves = _code_fixture()
    plan = read_plan(study.PLAN)
    groups = plan["blocks"]
    assert {len(g["items"]) for g in groups} == {13, 14}
    assert sorted(i["index"] for g in groups for i in g["items"]) == list(range(164))
    result = summarize(data, halves)
    assert result["outcomes"][C] == {"pass": 164}
    delta = result["paired_comparisons"][f"{C}_vs_{B}"]
    assert delta["bootstrap_95_ci"]["accuracy_diff_pp_95_ci"] == [100., 100.]
    assert delta["correct_per_minute_diff"] == 60.
    assert result["conditional_randomization"]["assignments"] == 216
    partial = dict(data, complete=False, runs=data["runs"][:4])
    assert summarize(partial, halves, partial=True)["validated_runs"] == 4
    with pytest.raises(ValueError, match="incomplete"):
        summarize(partial, halves)


def test_reject_tampered_verdicts_and_hashes():
    data, halves = _code_fixture()
    row = next(iter(data["runs"][0]["prompts"].values()))
    initial = row["score"]
    for update in (dict(correct=not initial["correct"]), dict(outcome="unknown"),
                   dict(truncated=True), dict(visible_sha256="oops"), dict(program_sha256=None),
                   dict(outcome="length", correct=False, truncated=True, program_sha256=None)):
        row["score"] = dict(initial, **update)
        with pytest.raises(ValueError, match="grading"):
            summarize(data, halves)
    row["score"] = initial
    row["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="lengths"):
        summarize(data, halves)


def test_incomplete_answers_not_executed(monkeypatch):
    def no_grading(_):
        pytest.fail("unexpected execution")
    monkeypatch.setattr(study.judge, "execute", no_grading)
    for text, finish, result in (("any", "length", "length"), (" \n", "stop", "empty")):
        score = study.grade({}, text, finish)
        assert score["outcome"] == result and score["program_sha256"] is None
        assert not score["correct"]
    with pytest.raises(ValueError, match="finish"):
        study.grade({}, "answer", "error")


def test_size_bound_applies_to_each_group():
    orders = [o for o, _ in study.design()]
    sizes = [len(g) for _, g in study.design()]
    totals = [{arm: (size, 100) for arm in study.ARMS} for size in sizes]
    assert study.BLOCKS == 12
    from scripts.summarize_counterbalanced import randomization
    assert randomization(orders, totals, sizes=sizes)["observed"] == 0
    totals[sizes.index(13)][B] = (14, 100)
    with pytest.raises(ValueError, match="invalid correct count"):
        randomization(orders, totals, sizes=sizes)
