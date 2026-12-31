"""CPU tests for renewal serving benchmark and summary."""
from __future__ import annotations

from collections import Counter
import copy
import json

import pytest

from scripts import bench_renewal as bss, summarize_renewal as srs
from test_ranked_serving import _row
from test_summarize_numeric import _startup


def _make_study(plan, *, pilot: bool = False):
    from scripts.bench_vnext_e2e import aggregate_mode_metrics, parse_macos_swap_usage

    swap = parse_macos_swap_usage("total = 2048.00M used = 256.00M free = 1792.00M")
    rise = parse_macos_swap_usage("total = 2048.00M used = 1280.00M free = 768.00M")
    manifest, _ = bss.controls(plan, pilot)
    ref_path = bss.partition.OUTPUT
    ref = json.loads(ref_path.read_bytes())["manifest"]
    manifest.update(hardware=ref["hardware"], versions=ref["versions"])
    for field in (
        "batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
        "tokenizer.json", "config.json", "model.safetensors.index.json",
    ):
        manifest["sha256"][field] = ref["sha256"][field]
    horizons = plan["horizons"]
    runs = []
    for i, block in enumerate(plan["blocks"]):
        for slot, mode in enumerate(block["order"]):
            spike = i == 1 and mode == "group"
            dur = 1.5 if mode == "group" else 1.0
            prompts = {}
            for it in block["items"]:
                row = _row(dur, 100.0 + slot)
                prompts[str(it["index"])] = row
            runs.append(dict(
                block=i,
                mode=mode,
                horizons=list(horizons) if mode == "rolling" else None,
                profile_verified=True,
                guard_tier=bss.numeric.GUARD,
                prompts=prompts,
                summary=aggregate_mode_metrics(prompts),
                swap_before=swap,
                swap_after=rise if spike else swap,
                swap_delta_mb=1024.0 if spike else 0.0,
                **_startup(),
            ))
    return dict(manifest=manifest, runs=runs, complete=True)


def test_two_arm_design_and_controls():
    assert bss.ARMS == ("group", "rolling")
    assert bss.BLOCKS == 12 and bss.SIZE == 12
    assert bss.FROZEN == bss.numeric.digest(bss.PLAN.read_bytes())
    assert bss.FROZEN != "0" * 64
    groups, pilot_ids = bss.design()
    assert len(groups) == 12
    assert all(len(ids) == 12 for _, ids in groups)
    assert len(pilot_ids) == 2
    used = [idx for _, ids in groups for idx in ids] + list(pilot_ids)
    assert len(used) == len(set(used)) == 146 and not (set(used) & bss.excluded())
    startup_plan = bss.bench_startup.read_plan()
    startup_ids = {it["index"] for blk in startup_plan["blocks"] for it in blk["items"]}
    startup_ids.update(it["index"] for it in startup_plan.get("pilot", {}).get("items", []))
    assert not (set(used) & startup_ids)
    order_counts = Counter(tuple(o) for o, _ in groups)
    assert order_counts == Counter({("group", "rolling"): 6, ("rolling", "group"): 6})

    plan = bss.read_plan()
    pilot_plan = bss.read_plan(pilot=True)
    assert len(pilot_plan["blocks"]) == 1
    assert [x["index"] for x in pilot_plan["blocks"][0]["items"]] == pilot_ids
    assert pilot_plan["blocks"][0]["order"] == ["rolling", "group"]
    assert plan["pilot"]["items"] == pilot_plan["blocks"][0]["items"]

    manifest, payload = bss.controls(plan, False)
    assert manifest["modes"] == ["group", "rolling"]
    assert isinstance(payload, (bytes, bytearray))
    expected_horizons = [c // 6 - 8 for c in json.loads(payload)["profiles"][bss.hooks.ARM]["caps_050"]]
    assert bss._horizons_from_payload(payload) == expected_horizons


def test_summarize_aggregate_and_partial():
    plan = bss.read_plan()
    data = _make_study(plan)
    report = srs.summarize(data, plan)

    assert report["plan_sha256"] == bss.FROZEN
    assert report["band_totals"]["rolling"]["1-2"]["count"] == 24
    assert report["band_totals"]["group"]["3-12"]["count"] == 120
    assert set(report["arms"]) == {"group", "rolling"}
    assert report["arms"]["group"]["correct_per_minute"] == pytest.approx(0.0)
    assert report["arms"]["rolling"]["correct_per_minute"] == pytest.approx(0.0)

    rand = report["randomization"]
    assert rand["assignments"] == 924
    assert rand["observed"] == pytest.approx(0.0)
    assert rand["as_or_more_extreme"] == 924
    assert rand["p_two_sided"] == pytest.approx(1.0)

    assert "bootstrap" in report
    assert report["swap_sensitivity"]["omitted_group_ids"] == [2]

    partial = dict(data, runs=data["runs"][:5], complete=False)
    partial_summary = srs.summarize(partial, plan, partial=True)
    assert partial_summary["validated_runs"] == 5
    with pytest.raises(ValueError, match="incomplete"):
        srs.summarize(partial, plan)

    pilot_plan = bss.read_plan(pilot=True)
    pilot_data = _make_study(pilot_plan, pilot=True)
    pilot_report = srs.summarize(pilot_data, pilot_plan, pilot=True)
    assert pilot_report["complete"] is True
    assert pilot_report["band_totals"]["rolling"]["1-2"]["count"] == 2
    assert "randomization" in pilot_report and pilot_report["randomization"] is None


def test_randomization_two_arm_exact():
    orders = [["group", "rolling"]] * 6 + [["rolling", "group"]] * 6
    group_slot_outcomes = [
        {0: (8, 60000), 1: (10, 60000)} if order[0] == "group" else {0: (10, 60000), 1: (8, 60000)}
        for order in orders
    ]
    rand = srs._randomization_two_arm(orders, group_slot_outcomes)
    assert rand["assignments"] == 924
    assert rand["observed"] == pytest.approx(2.0)
    assert rand["as_or_more_extreme"] == 2


@pytest.mark.parametrize("mutate", [
    lambda d: d["runs"][0].update(mode="bogus"),
    lambda d: next(r for r in d["runs"] if r["mode"] == "group").__delitem__("horizons"),
    lambda d: next(r for r in d["runs"] if r["mode"] == "group").update(horizons=[1, 2, 3]),
    lambda d: next(r for r in d["runs"] if r["mode"] == "rolling").update(horizons=None),
    lambda d: next(r for r in d["runs"] if r["mode"] == "rolling").update(horizons=[1, 2, 3]),
    lambda d: d["runs"][0].__delitem__("warmup_counts"),
    lambda d: d["runs"][0].__delitem__("swap_delta_mb"),
    lambda d: d["runs"].pop(),
    lambda d: next(iter(d["runs"][0]["prompts"].values())).update(partition="ff"),
    lambda d: next(iter(d["runs"][0]["prompts"].values())).update(proposal_log="00"),
    lambda d: next(iter(d["runs"][0]["prompts"].values())).update(ttft_ms=-1.0),
])
def test_validate_rejects_tamper_and_malformed_rows(mutate):
    plan = bss.read_plan()
    data = _make_study(plan)
    bad = copy.deepcopy(data)
    mutate(bad)
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        srs.validate(bad, plan, partial=True)


def test_summarize_scoring_and_exact_randomization():
    from scripts.bench_vnext_e2e import aggregate_mode_metrics

    plan = bss.read_plan()
    for blk in plan["blocks"]:
        for it in blk["items"][:2]:
            it["answer_sha256"] = bss.numeric.digest(b"42")
    data = _make_study(plan)
    for run in data["runs"]:
        for key in list(run["prompts"].keys())[:2]:
            run["prompts"][key]["score"].update(correct=True, prediction="42")
        run["summary"] = aggregate_mode_metrics(run["prompts"])

    report = srs.summarize(data, plan)
    assert report["arms"]["group"]["correct_per_minute"] == pytest.approx(2 / 18 * 60)
    assert report["arms"]["rolling"]["correct_per_minute"] == pytest.approx(2 / 12 * 60)
    assert report["band_totals"]["group"]["1-2"]["correct"] == 24
    assert report["band_totals"]["rolling"]["1-2"]["correct"] == 24
    assert report["band_totals"]["group"]["3-12"]["correct"] == 0
    assert report["band_totals"]["rolling"]["3-12"]["correct"] == 0

    rand = report["randomization"]
    assert rand["assignments"] == 924
    assert rand["observed"] == pytest.approx(2 / 12 * 60 - 2 / 18 * 60)
    assert rand["p_two_sided"] == pytest.approx(2 / 924)

