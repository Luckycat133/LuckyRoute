"""CPU tests for startup replacement serving benchmark and summary."""
from __future__ import annotations

from collections import Counter
import copy
from itertools import permutations
import json

import pytest

from scripts import bench_startup as bss, summarize_startup as sss
from test_ranked_serving import _row
from test_summarize_numeric import _startup


def _rules(mode: str, n_prompts: int) -> str:
    total = n_prompts + 1
    if mode == "forecast":
        return "F" * total
    if mode == "plain":
        return "P" * total
    return ("FFF" + "P" * max(0, total - 3))[:total]


def _make_study(plan, *, pilot: bool = False):
    from scripts.bench_vnext_e2e import aggregate_mode_metrics, parse_macos_swap_usage

    swap = parse_macos_swap_usage("total = 2048.00M used = 256.00M free = 1792.00M")
    rise = parse_macos_swap_usage("total = 2048.00M used = 1280.00M free = 768.00M")
    manifest, _ = bss.controls(plan, pilot)
    ref_path = bss.ranked.physical.partition.OUTPUT
    ref = json.loads(ref_path.read_bytes())["manifest"]
    manifest.update(hardware=ref["hardware"], versions=ref["versions"])
    for field in (
        "batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
        "tokenizer.json", "config.json", "model.safetensors.index.json",
    ):
        manifest["sha256"][field] = ref["sha256"][field]
    runs = []
    for i, block in enumerate(plan["blocks"]):
        for slot, mode in enumerate(block["order"]):
            spike = i == 1 and mode == "forecast"
            dur = {"startup": 1.2, "forecast": 1.0, "plain": 1.5}[mode]
            prompts = {str(it["index"]): _row(dur, 100.0 + slot) for it in block["items"]}
            runs.append(dict(
                block=i, mode=mode, profile_verified=True, guard_tier=bss.numeric.GUARD,
                prompts=prompts, active_rules=_rules(mode, len(prompts)),
                summary=aggregate_mode_metrics(prompts), swap_before=swap,
                swap_after=rise if spike else swap, swap_delta_mb=1024.0 if spike else 0.0,
                **_startup(),
            ))
    return dict(manifest=manifest, runs=runs, complete=True)


def test_design_disjoint_and_plan_contract():
    assert bss.ARMS == ("forecast", "plain", "startup")
    assert bss.bench is bss.ranked.bench
    groups, pilot_ids = bss.design()
    assert len(groups) == bss.BLOCKS == 12
    assert all(len(ids) == bss.SIZE == 18 for _, ids in groups)
    assert len(pilot_ids) == 4
    used = [idx for _, ids in groups for idx in ids] + list(pilot_ids)
    assert len(used) == len(set(used)) == 220 and not (set(used) & bss.excluded())
    assert Counter(tuple(o) for o, _ in groups) == Counter(list(permutations(bss.ARMS)) * 2)

    plan = bss.read_plan()
    pilot_plan = bss.read_plan(pilot=True)
    assert len(pilot_plan["blocks"]) == 1
    assert [x["index"] for x in pilot_plan["blocks"][0]["items"]] == pilot_ids
    assert plan["pilot"]["items"] == pilot_plan["blocks"][0]["items"]


def test_summarize_full_and_partial_validation():
    plan = bss.read_plan()
    data = _make_study(plan)
    report = sss.summarize(data, plan)

    primary = report["primary_randomization_startup_minus_plain"]
    secondary = report["secondary_randomization_startup_minus_forecast"]
    assert primary["observed"] == -64800
    assert primary["assignments"] == 216
    assert secondary["observed"] == 43200
    assert secondary["assignments"] == 216

    holm = report["holm_adjusted"]
    assert holm["startup_minus_plain_ms"]["holm_p_two_sided"] == pytest.approx(4 / 216)
    assert holm["startup_minus_forecast_ms"]["holm_p_two_sided"] == pytest.approx(4 / 216)

    splits = report["split_1_2_vs_3_18"]
    assert splits["1-2"]["startup"]["count"] == 24
    assert splits["3-18"]["startup"]["count"] == 192
    assert splits["1-2"]["startup"]["total_ms"] + splits["3-18"]["startup"]["total_ms"] == 216 * 1200
    swap_sens = report["swap_sensitivity"]
    assert swap_sens["omitted_group_ids"] == [2]
    assert swap_sens["retained_wall_ratio_startup_vs_plain"] == pytest.approx(0.8)
    assert swap_sens["retained_wall_ratio_startup_vs_forecast"] == pytest.approx(1.2)

    partial = dict(data, runs=data["runs"][:7], complete=False)
    assert sss.summarize(partial, plan, partial=True)["validated_runs"] == 7
    with pytest.raises(ValueError, match="incomplete"):
        sss.summarize(partial, plan)

    pilot_plan = bss.read_plan(pilot=True)
    pilot_data = _make_study(pilot_plan, pilot=True)
    pilot_report = sss.summarize(pilot_data, pilot_plan, pilot=True)
    assert pilot_report["split_1_2_vs_3_18"]["1-2"]["startup"]["count"] == 2


@pytest.mark.parametrize("mutate", [
    lambda d: d["runs"][0].update(
        active_rules=("F" if d["runs"][0]["active_rules"][0] == "P" else "P") + d["runs"][0]["active_rules"][1:]
    ),
    lambda d: d["runs"][0].update(active_rules="F" * 18),
    lambda d: d["runs"][0].update(active_rules="F" * 20),
    lambda d: next(r for r in d["runs"] if r["mode"] == "startup").update(active_rules="FF" + "P" * 17),
    lambda d: next(r for r in d["runs"] if r["mode"] == "forecast").update(active_rules="F" * 18 + "P"),
    lambda d: next(r for r in d["runs"] if r["mode"] == "plain").update(active_rules="P" * 18 + "F"),
    lambda d: d["runs"][0].update(mode="bogus"),
    lambda d: next(iter(d["runs"][0]["prompts"].values())).update(verifier_misses=999),
    lambda d: next(iter(d["runs"][0]["prompts"].values())).update(ttft_ms=-1.0),
])
def test_validate_rejects_tamper_and_malformed_rows(mutate):
    plan = bss.read_plan()
    data = _make_study(plan)
    bad = copy.deepcopy(data)
    mutate(bad)
    with pytest.raises(ValueError):
        sss.validate(bad, plan, partial=True)


def test_validate_rule_bytes_contract():
    assert bss._validate_rule_bytes(b"FFFPP", 5, "startup") == "FFFPP"
    for raw in (b"FFFFP", b"FFFP", b"XXXPP"):
        with pytest.raises(ValueError):
            bss._validate_rule_bytes(raw, 5, "startup")
    with pytest.raises(ValueError):
        bss._validate_rule_bytes(b"FFFPP", 5, "unknown")

