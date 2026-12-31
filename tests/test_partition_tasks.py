"""Synthetic verifier geometry, frozen populations and digest comparisons."""
import json

import pytest

from test_summarize_numeric import _startup

from scripts import bench_partition_tasks as run, summarize_partition_tasks as report


def test_checkpoint_preserves_valid_prefix_on_failed_validation(tmp_path):
    out = tmp_path/"study.json"
    out.write_text("previous")
    data = dict(runs=[dict(prompts={"item": {}})])
    with pytest.raises(KeyError):
        run.checkpoint(out, data, run.read_plan())
    assert out.read_text() == "previous"
    unverified = tmp_path/"study.json.unverified"
    assert json.loads(unverified.read_text()) == data
    data["runs"][0]["prompts"]["item"]["text_preview"] = "secret"
    with pytest.raises(ValueError, match="text"):
        run.checkpoint(out, data, run.read_plan())
    assert "secret" not in unverified.read_text()


def test_protocol_and_disjointness(tmp_path):
    plan = run.read_plan()
    ids = {item["index"] for item in plan["items"]}
    reserved = {x for _, block in run.counter.design() for x in block}
    assert not ids.intersection(reserved | set(run.numeric.indices()))
    assert len(ids) == run.N and min(ids) >= 256
    path = tmp_path/"altered.json"
    path.write_bytes(run.PLAN.read_bytes()+b" ")
    with pytest.raises(ValueError, match="unexpected"):
        run.read_plan(path)


def test_decode_rejects_missing_cycle_and_duplicate_boundaries():
    assert run.decode(bytes([0, 0x42, 0x32, 0, 0x21]), 2) == ["4232", "21"]
    for trace in (b"", b"\x21", b"\x00\x11", b"\x00\x00\x21", b"\x00\x21\x00"):
        with pytest.raises(ValueError):
            run.decode(trace, 2)


def test_dropped_positions_and_trailing_queue():
    row = dict(partition="432122", proposal_log="900902", mtp_cycles=3, mtp_tokens=6)
    assert report.geometry(row, False) == dict(calls=3, verified=8, retained=6, dropped=2,
                                                rejections=2, wide=1, trailing=1,
                                                above_eight=2, copied_above_eight=1)
    for changed in (dict(partition="402122"), dict(partition="9932ff"), dict(mtp_cycles=4),
                    dict(mtp_tokens=8), dict(mtp_tokens=5), dict(proposal_log="040401"),
                    dict(proposal_log="ff"), dict(proposal_log=None), dict(proposal_log="FF9981")):
        with pytest.raises(ValueError):
            report.geometry(dict(row, **changed), False)
    with pytest.raises(ValueError, match="geometry"):
        report.geometry(row, True)


def test_all_required_fields_and_stopped_subpopulation():
    score = dict(truncated=False, visible_sha256="a"*64, prediction="8", correct=True)
    a = dict(text_sha16="b"*16, completion_tokens=7, score=score)
    assert report.matches(a, a)["match"]
    for b in (dict(a, text_sha16="f"*16), dict(a, completion_tokens=10),
              dict(a, score=dict(score, visible_sha256="c"*64)),
              dict(a, score=dict(score, truncated=True, correct=False))):
        assert not report.matches(a, b)["match"]
    b = dict(a, score=dict(score, truncated=True, correct=False))
    assert report.matches(b, b)["match"] and not report.matches(b, b)["stopped_match"]
    with pytest.raises(ValueError, match="scoring"):
        report.matches(a, dict(a, score=dict(score, prediction="9")))


def test_full_summary_checks_server_counters_and_protocol():
    plan = run.read_plan()
    header, _ = run.controls(plan)
    header.update(hardware={}, versions={})
    for key in ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
                "tokenizer.json", "config.json", "model.safetensors.index.json"):
        header["sha256"][key] = "a"*64
    swap = run.bench.parse_macos_swap_usage("total = 1024.00M used = 256.00M free = 768.00M")
    data = dict(manifest=header, runs=[], complete=True)
    for mode in run.ORDER:
        prompts = {}
        for i in run.indices():
            alt = mode == "call_short" and i % 2
            prompts[str(i)] = dict(
                measured=True, mtp_cycles=1, mtp_tokens=3, completion_tokens=2,
                proposal_log="03", partition="22" if mode.endswith("_short") else "32",
                score=dict(visible_sha256="f"*64, prediction=None, correct=False, truncated=False),
                prompt_tokens=42, text_sha16=("a" if alt else "b")*16,
                server_tokens=2, moe_hits=9, moe_misses=1, ssd_mb_read=18.8,
                moe_hit_pct=90., mtp_tok_per_cycle=3., mtp_accept_pct=50.,
                total_s=1., server_sec=.5, server_tok_s=4., ttft_ms=90.)
        data["runs"].append(dict(**_startup(), mode=mode, profile_verified=True, guard_tier=run.numeric.GUARD,
                                 swap_before=swap, swap_after=swap, swap_delta_mb=0., prompts=prompts,
                                 summary=run.bench.aggregate_mode_metrics(prompts)))
    result = report.summarize(data, plan)
    assert result["carry_vs_reset"]["wins"] == sum(i%2 for i in run.indices())
    assert result["schedules"]["epoch"]["match"] == run.N
    data["runs"][0]["prompts"][str(run.indices()[0])]["partition"] = "32"
    with pytest.raises(ValueError, match="geometry"):
        report.summarize(data, plan)


def test_counter_comparison_uses_paired_names():
    def arm(seq):
        return {str(i): dict(moe_hits=10, moe_misses=v, mtp_cycles=2, completion_tokens=4)
                for i, v in enumerate(seq)}
    x = arm([5, 8, 2])
    y = dict(reversed(list(arm([3, 7, 9]).items())))
    result = report.traffic(x, y, ["1", "0"])
    assert result["usual"]["lookups"] == 33
    assert result["short"]["misses"] == 10
    assert result["fewer"] == 2 and result["more"] == 0
    assert result["miss_delta"] == -3
    assert result["omit_one_delta"] == [-2, -1]
    assert report.traffic(x, y, []) is None
    assert report.traffic(x, y, ["2"])["omit_one_delta"] is None


def test_proposal_log_tracks_request_boundaries_and_raw_copies(tmp_path):
    class Adapter:
        def start(self):
            for step, width, copied in [(0, 8, False), (1, 16, True), (0, 3, True)]:
                self.on_proposal(step, width, copied)
            return self

    binding = run.fixed_worker.start(Adapter(), tmp_path)
    payload = (tmp_path/"proposals.bin").read_bytes()
    assert run.decode(payload, 2) == ["0890", "83"]
    with pytest.raises(ValueError):
        run.decode(payload, 1)
    with pytest.raises(ValueError, match="proposal width"):
        binding.on_proposal(0, 128, False)
    row = dict(proposal_log="0890", partition="8883", mtp_cycles=2, mtp_tokens=12)
    counts = report.geometry(row, False)
    assert counts["copied_above_eight"] == counts["above_eight"] == 1
    assert counts["verified"] == 16

