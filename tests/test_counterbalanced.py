"""Independent enumeration and tamper tests. No live model or dataset."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import permutations, product
import json

import pytest

from scripts import bench_counterbalanced as study
from scripts import bench_numeric as numeric
from scripts.summarize_counterbalanced import randomization, read_plan, summarize
from test_summarize_numeric import _engine_counters, _make_half

A, B, C = study.ARMS


def test_plan_is_balanced_disjoint_and_frozen(tmp_path):
    plan = read_plan(study.PLAN)
    orders = Counter(tuple(g["order"]) for g in plan["blocks"])
    assert orders == Counter(list(permutations(study.ARMS)) * 2)
    sample = {item["index"] for block in plan["blocks"] for item in block["items"]}
    assert len(sample) == 288 and sample.isdisjoint(numeric.indices())
    path = tmp_path / study.PLAN.name
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="frozen design"):
        read_plan(path)


def test_randomization_uses_both_slots_in_every_block():
    orders = [o for o, _ in study.design()]
    totals = [{A: (0, 1), B: (10, 12000), C: (10, 6000)} for _ in orders]
    result = randomization(orders, totals)
    assert result == {"observed": 50., "assignments": 216, "as_or_more_extreme": 2,
                      "p_two_sided": 2/216}
    for i, order in enumerate(orders):
        for j, arm in enumerate(order):
            totals[i][arm] = (10+j, (j+1)*31000)
    assert randomization(orders, totals)["as_or_more_extreme"] == 216
    assert randomization(orders, totals)["observed"] == 0
    with pytest.raises(ValueError):
        randomization(orders[:-1], totals[:-1])
    totals[7][C] = (3, 0)
    with pytest.raises(ValueError):
        randomization(orders, totals)


def test_all_slot_swaps_independent_reference():
    orders = [o for o, _ in study.design()]
    totals = [{A: (1, 1), B: (i, 15000+7*i), C: (13-i, 17000+2*i*i)} for i in range(12)]
    # Check all 2^12 label swaps. Keep only the balanced permutations.
    balance = Counter(map(tuple, orders))
    eligible = []
    switch = {A: A, B: C, C: B}
    for swap in product((False, True), repeat=len(orders)):
        candidate = [tuple(switch[x] if yes else x for x in seq)
                     for yes, seq in zip(swap, orders)]
        if Counter(candidate) != balance:
            continue
        def rate(label):
            rows = [block[switch[label] if yes else label] for yes, block in zip(swap, totals)]
            hits, ms = zip(*rows)
            return Fraction(60000*sum(hits), sum(ms))
        eligible.append(rate(C)-rate(B))
    assert len(eligible) == 216
    observed = randomization(orders, totals)
    assert observed["observed"] == float(eligible[0])
    assert observed["as_or_more_extreme"] == sum(abs(d) >= abs(eligible[0]) for d in eligible)


def _fixture():
    halves = [_make_half(phase) for phase in (0, 1)]
    ref = halves[0]["manifest"]
    manifest = study.controls(study.inputs(), study.PLAN)
    manifest["sha256"].update(ref["sha256"])
    manifest.update(versions=ref["versions"], hardware=ref["hardware"])
    runs = []
    for i, block in enumerate(read_plan(study.PLAN)["blocks"]):
        for mode in block["order"]:
            prompts = {}
            for item in block["items"]:
                prompts[str(item["index"])] = {
                    "measured": True, "completion_tokens": 16, "prompt_tokens": 50,
                    "total_s": 1.0 if mode == C else 1.5,
                    "ttft_ms": 200., "server_tok_s": 25., "text_sha16": "0"*16,
                    "moe_misses": 10, "ssd_mb_read": 188.0,
                    "score": {"prediction": None, "truncated": False, "correct": False},
                }
            runs.append(_engine_counters(dict(block=i, mode=mode, profile_verified=True,
                                              guard_tier=numeric.GUARD, prompts=prompts)))
    return dict(complete=True, runs=runs, manifest=manifest), halves


def test_summary_and_partial():
    data, halves = _fixture()
    result = summarize(data, halves)
    assert result["n_items"] == 288
    pair = result["paired_comparisons"][f"{C}_vs_{B}"]
    assert pair["wall_s_ratio"] == pytest.approx(2/3)
    assert pair["bootstrap_95_ci"]["aggregate_tok_per_s_ratio_95_ci"] == [1.5, 1.5]
    assert result["arms"][C]["by_slot"][2]["total_s"] == 96
    assert result["conditional_randomization"]["p_two_sided"] == 1
    data["complete"] = False
    data["runs"] = data["runs"][:4]
    assert summarize(data, halves, partial=True) == dict(complete=False, validated_runs=4)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(data, halves)
    next(iter(data["runs"][-1]["prompts"].values()))["score"]["correct"] = True
    with pytest.raises(ValueError, match="correctness"):
        summarize(data, halves, partial=True)


def test_changed_runtime_or_order():
    data, halves = _fixture()
    swapped = deepcopy(data)
    swapped["runs"][2:4] = reversed(swapped["runs"][2:4])
    with pytest.raises(ValueError, match="order"):
        summarize(swapped, halves)
    for name in ("bench_counterbalanced.py", "config.json", study.PLAN.name):
        changed = deepcopy(data)
        changed["manifest"]["sha256"][name] = "f"*64
        with pytest.raises(ValueError, match="fingerprint"):
            summarize(changed, halves)
