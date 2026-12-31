"""Archive, protocol and counter checks for physical victim protection."""
from collections import Counter
from itertools import permutations
from zipfile import ZipFile

import pytest

from test_summarize_numeric import _startup

from luckyroute.pin_runtime import Event
from scripts import bench_pin_serving as run, summarize_pin_serving as report


def test_frozen_protocol_disjoint(tmp_path):
    plan = run.read_plan()
    pilot = run.read_plan(pilot=True)
    assert pilot["blocks"] == [plan["pilot"]]
    reserved = set(run.numeric.indices()) | set(run.partition.indices())
    for _, ids in run.partition.counter.design():
        reserved.update(ids)
    prompts = [x for b in plan["blocks"] + pilot["blocks"] for x in b["items"]]
    assert len({x["prompt_sha256"] for x in prompts}) == len(prompts) == 98
    assert len({x["index"] for x in prompts}) == 98
    assert not reserved.intersection(x["index"] for x in prompts)
    assert Counter(tuple(b["order"]) for b in plan["blocks"]) == Counter(list(permutations(run.ARMS))*2)
    changed = tmp_path/"other.json"
    changed.write_bytes(run.PLAN.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="unexpected"):
        run.read_plan(changed)


def test_two_sided_randomization_and_balance():
    orders = [order for order, _ in run.design()[0]]
    assert report.randomization(orders, [0]*12)["p_two_sided"] == 1
    assert report.randomization(orders, [-1]*12) == dict(
        observed=-12, differences=[-1]*12, assignments=216, as_or_more_extreme=2,
        p_two_sided=2/216, omit_group_range=[-11, -11])
    # All differences can be explained by a fixed preference for going first.
    gaps = [o.index("guard")-o.index("plain") for o in orders]
    assert report.randomization(orders, gaps)["p_two_sided"] == 1
    for bad_orders, values in ((orders[:-1], [1]*12), (orders, [True]*12), (orders, [-1]*11)):
        with pytest.raises(ValueError):
            report.randomization(bad_orders, values)


def test_zip_roundtrip_and_ambiguous_names(tmp_path):
    data = {"payload": 1}
    binary = {"00/plain/123.bin": b"\0\1"}
    path = tmp_path/"data.zip"
    run.save(path, data, binary)
    assert run.read(path) == (data, binary)
    with pytest.warns(UserWarning, match="Duplicate"), ZipFile(path, "a") as archive:
        archive.writestr("measurements.json", "{}")
    with pytest.raises(ValueError, match="duplicate"):
        run.read(path)


def _pilot(serving_manifest):
    plan = run.read_plan(pilot=True)
    header, payload = run.controls(plan, True)
    serving_manifest(header)
    swap = run.bench.parse_macos_swap_usage("total = 1024.00M used = 256.00M free = 768.00M")
    data = dict(manifest=header, runs=[], complete=True)
    config = run.config(payload)
    traces = {}
    for arm in plan["pilot"]["order"]:
        width = 2 if arm == "short" else 3
        prompts = {}
        events = []
        for hot in config["hot"]:
            ids = tuple(hot.nonzero()[0][:6].tolist())
            events.append(Event(ids*width, (6, 0, 0, 0, 0, 0, 0, 0, 0), ids, ()))
        raw = bytes(run.trace.pack(0, width, 2, events))
        for item in plan["pilot"]["items"]:
            key = str(item["index"])
            traces[run.member(0, arm, key)] = raw
            prompts[key] = dict(
                measured=True, proposal_log="03", mtp_cycles=1, mtp_tokens=3, completion_tokens=2,
                trace_sha256=run.numeric.digest(raw), score=dict(
                    visible_sha256="b"*64, prediction=None, correct=False, truncated=False),
                prompt_tokens=42, text_sha16="a"*16, server_tokens=2,
                moe_hits=240, moe_misses=0, ssd_mb_read=0., moe_hit_pct=100.,
                mtp_tok_per_cycle=3., mtp_accept_pct=50., total_s=1., server_sec=.5,
                server_tok_s=4., ttft_ms=90.)
        data["runs"].append(dict(**_startup(), block=0, mode=arm, profile_verified=True, guard_tier=run.numeric.GUARD,
                                 swap_before=swap, swap_after=swap, swap_delta_mb=0., prompts=prompts,
                                 summary=run.bench.aggregate_mode_metrics(prompts)))
    return data, traces, plan


def test_pilot_scoring_and_invalid_evidence(serving_manifest):
    data, spans, plan = _pilot(serving_manifest)
    out = report.summarize(data, spans, plan, pilot=True)
    assert out["randomization"] is None
    assert out["live"]["guard"]["lookups"] == 480
    assert out["live"]["guard"]["dropped"] == 2
    assert out["paired"]["short_vs_guard"]["emitted"] == 2
    assert out["paired"]["short_vs_guard"]["selected"] == 0
    assert [(p["position"], p["initial"], p["change"]) for p in out["position_diagnostics"]] == [
        (1, 1, 0), (2, 1, 0)]
    assert out["simulated"]["minimum"]["guard"]["48"] == 0
    key = next(iter(spans))
    with pytest.raises(ValueError, match="digest"):
        report.validate(data, dict(spans, **{key: spans[key][:-1]}), plan, pilot=True)
    with pytest.raises(ValueError, match="extra"):
        report.validate(data, dict(spans, extra=b""), plan, pilot=True)
    with pytest.raises(ValueError, match="runtime"):
        report.validate(data, spans, plan)
    row = next(iter(data["runs"][0]["prompts"].values()))
    row["score"]["correct"] = True
    with pytest.raises(ValueError, match="correctness"):
        report.validate(data, spans, plan, pilot=True)


def test_trailing_retained_inputs_not_compared():
    def row(*ids):
        return [(len(ids), len(ids), [Event(ids, (), (), ())])]
    assert report.emitted(row(2, 3, 4), 2) == report.emitted(row(2)+row(3), 2)
    assert report.emitted(row(2, 3, 4), 2) != report.emitted(row(2, 5), 2)
    with pytest.raises(ValueError):
        report.emitted(row(2), 2)



def test_interval_replay_on_pilot(serving_manifest):
    from scripts import replay_interval_guard as policy

    summary = policy.summarize(*_pilot(serving_manifest), pilot=True)
    for v in summary["totals"].values():
        assert v["tied"] == 2 and v["misses"] == v["peak_combined"] == 0
