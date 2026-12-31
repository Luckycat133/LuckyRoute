"""Test committed Cache-Prior proposals, schedule control and scoring."""

import numpy as np
import pytest

from test_summarize_numeric import _startup

from luckyroute import prior_metal
from luckyroute.prior_runtime import PriorAdapter
from scripts import bench_prior_serving as run, summarize_prior_serving as report
from scripts.check_prior_metal import oracle
from test_epoch_runtime import Sequence, worker


@pytest.mark.parametrize("boosts,mode", [
    ([.1]*39, "prior"), ([.1]*41, "reset"), ([-.1]*40, "carry"),
    ([float("nan")]*40, "prior"), ([1]*40, "prior"), ([.1]*40, "other")])
def test_bad_boosts_or_mode(worker, boosts, mode):
    rt, server, *_ = worker
    with pytest.raises(ValueError):
        PriorAdapter(rt, server, np, mode=mode, boosts=boosts, observe=None)


@pytest.mark.parametrize("mode", run.ARMS)
def test_retained_proposals_and_new_sequence(worker, monkeypatch, mode):
    rt, bg, step, history = worker
    calls = []
    events = []
    boosts = run.boosts()

    def gate(scores, bias, mask, params, k, prior, *, recover):
        t, lid = divmod(len(calls), 40)
        assert params[1] == np.float32(boosts[lid]) and recover == (mode != "prior")
        # Distinguish proposed IDs from final selections. Verify row order.
        proposed = np.arange(k*len(scores), dtype=np.uint32).reshape(len(scores), k)+t*50+lid
        calls.append((prior, proposed))
        return proposed+100, np.ones_like(proposed, dtype="f"), proposed

    monkeypatch.setattr(prior_metal, "route", gate)
    binding = PriorAdapter(rt, bg, np, mode=mode, boosts=boosts, observe=lambda *a: events.append(a)).start()
    try:
        seq = Sequence()
        step(4, 2, seq)
        step(7, 7, seq)  # Cross position 8, retain only the last proposal.
        step(2, 1, seq)
        step(3, 1, Sequence())
        assert events == [(0, 4, 2), (1, 7, 7), (2, 2, 1), (0, 3, 1)]
        assert not history and len(calls) == 160
        for lid in range(40):
            assert calls[lid][0] is calls[lid+120][0] is None
            if mode == "carry":
                np.testing.assert_array_equal(calls[40+lid][0], calls[lid][1][:2])
                np.testing.assert_array_equal(calls[80+lid][0], calls[40+lid][1][-1:])
            else:
                assert calls[40+lid][0] is calls[80+lid][0] is None
    finally:
        binding.close()


def test_fixed_order_recovery_and_boundary():
    x = np.tile(np.array([2., 1., .9, .7], "f"), (16, 1))
    x[0, 1] = 1.8
    hot = np.array([False, False, True, True])
    no, log = oracle(x, hot, 2, .376, 1)
    yes, same = oracle(x, hot, 2, .376, 8)
    np.testing.assert_array_equal(log, same)
    assert (no[1:, 1] == 2).all() and (yes[:8, 1] == 1).all() and (yes[8:, 1] == 2).all()


def test_disjoint_and_locked_plan(tmp_path):
    seq, pilot = run.design()
    ids = [x for _, sample in seq for x in sample]+pilot
    physical, extra = run.physical.design()
    earlier = set(run.numeric.indices()+run.partition.indices()+extra)
    for _, items in run.partition.counter.design()+physical:
        earlier.update(items)
    assert len(set(ids)) == len(ids) == 194 and min(ids) >= 256
    assert not set(ids) & earlier
    assert run.read_plan()["boosts"] == list(run.boosts())
    other = tmp_path/"altered.json"
    other.write_bytes(run.PLAN.read_bytes()+b" ")
    with pytest.raises(ValueError, match="unexpected"):
        run.read_plan(other)


def test_numeric_contrast_and_cycle_checks(serving_manifest):
    plan = run.read_plan()
    manifest, _ = run.controls(plan, False)
    serving_manifest(manifest)
    swap = run.bench.parse_macos_swap_usage("total = 1024.00M used = 256.00M free = 768.00M")
    data = dict(manifest=manifest, runs=[], complete=True)
    for b, block in enumerate(plan["blocks"]):
        for arm in block["order"]:
            prompts = {str(x["index"]): dict(
                measured=True, proposal_log="03", mtp_cycles=1, mtp_tokens=3, completion_tokens=2, partition="32",
                score=dict(visible_sha256="f"*64, prediction=None, correct=False, truncated=False),
                prompt_tokens=42, text_sha16="c"*16, server_tokens=2,
                moe_hits=9, moe_misses=1, ssd_mb_read=18.8, moe_hit_pct=90.,
                mtp_tok_per_cycle=3., mtp_accept_pct=50., total_s=1.,
                server_sec=.5, server_tok_s=4., ttft_ms=90.) for x in block["items"]}
            data["runs"].append(dict(**_startup(), block=b, mode=arm, prompts=prompts,
                                     profile_verified=True, guard_tier=run.numeric.GUARD,
                                     swap_before=swap, swap_after=swap, swap_delta_mb=0.,
                                     summary=run.bench.aggregate_mode_metrics(prompts)))
    out = report.summarize(data, plan)
    assert out["n_items"] == out["geometry"]["carry"]["dropped"] == 192
    assert out["conditional_randomization"]["assignments"] == 216
    assert out["fingerprints"]["carry_vs_prior"]["match"] == 192
    assert out["paired_comparisons"]["carry_vs_prior"]["correct_per_minute_diff"] == 0
    next(iter(data["runs"][0]["prompts"].values()))["partition"] = "31"
    with pytest.raises(ValueError, match="inconsistent"):
        report.summarize(data, plan)

