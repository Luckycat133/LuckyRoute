"""CPU-only unit, fuzz, and benchmark tests for luckyroute.prefill_coalescer."""

from __future__ import annotations

import os
import random
import tempfile
from unittest.mock import patch

import pytest

from luckyroute.prefill_coalescer import (
    DEFAULT_MAX_DECODE_BATCH,
    ENV_MAX_DECODE_BATCH,
    CoalescedIORun,
    ExpertSliceSpec,
    PrefillBypassConfig,
    PrefillBypassPolicy,
    SlicePlacement,
    benchmark_prefill_coalescing,
    coalesce_and_read_slices,
    execute_coalesced_runs,
    merge_expert_io_runs,
    read_run_bytes,
    resolve_max_decode_batch,
    summarize_coalesced_runs,
    unpack_run_slices,
    unpack_run_slices_by_index,
)


def _write_bytes(path: str, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def test_resolve_max_decode_batch_env_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_MAX_DECODE_BATCH, raising=False)
    assert resolve_max_decode_batch() == DEFAULT_MAX_DECODE_BATCH
    assert resolve_max_decode_batch(32) == 32
    monkeypatch.setenv(ENV_MAX_DECODE_BATCH, "24")
    assert resolve_max_decode_batch() == 24
    monkeypatch.setenv(ENV_MAX_DECODE_BATCH, "not_an_int")
    with pytest.raises(ValueError):
        resolve_max_decode_batch()


@pytest.mark.parametrize("nb", [0, 1, 2, 8, 15, 16])
def test_bypass_policy_preserves_decode_and_verify_batches(nb: int) -> None:
    policy = PrefillBypassPolicy()
    assert policy.should_bypass_hotroute(nb) is False
    d = policy.classify_phase(nb)
    assert d.bypass_hotroute is False and d.use_coalesced_io is False
    assert d.phase == ("empty" if nb == 0 else "decode_hotroute")


@pytest.mark.parametrize("nb", [17, 32, 64, 512, 2048])
def test_bypass_policy_bypasses_prefill_batches(nb: int) -> None:
    policy = PrefillBypassPolicy()
    assert policy.should_bypass_hotroute(nb) is True
    d = policy.classify_phase(nb)
    assert d.bypass_hotroute is True and d.use_coalesced_io is True and d.phase == "prefill_native_bypass"


def test_bypass_config_and_policy_validation() -> None:
    with pytest.raises(ValueError):
        PrefillBypassConfig(max_gap_bytes=-1)
    with pytest.raises(ValueError):
        PrefillBypassConfig(max_run_bytes=0)
    policy = PrefillBypassPolicy(PrefillBypassConfig(max_decode_batch=0))
    assert policy.should_bypass_hotroute(64) is False
    with pytest.raises(ValueError):
        policy.should_bypass_hotroute(-1)


def test_bypass_policy_dispatch_and_stats() -> None:
    policy = PrefillBypassPolicy()
    seen = []
    assert policy.dispatch(8, lambda: seen.append("n") or "n", lambda: seen.append("h") or "h") == "h"
    assert policy.dispatch(64, lambda: seen.append("n") or "n", lambda: seen.append("h") or "h") == "n"
    assert seen == ["h", "n"]
    assert (policy.decode_hotroute_calls, policy.decode_tokens_routed) == (1, 8)
    assert (policy.prefill_bypass_calls, policy.prefill_tokens_bypassed) == (1, 64)


def test_merge_coalescing_boundaries_overlaps_and_mixed_ids() -> None:
    s_merge = [(0, 0, 100, 0, "a"), (0, 200, 100, 1, "b")]
    assert len(merge_expert_io_runs(s_merge, max_gap_bytes=100)) == 1
    assert len(merge_expert_io_runs(s_merge, max_gap_bytes=99)) == 2
    s_cap = [(0, 0, 500, 0, "a"), (0, 500, 500, 1, "b")]
    assert len(merge_expert_io_runs(s_cap, max_gap_bytes=0, max_run_bytes=1000)) == 1
    assert len(merge_expert_io_runs(s_cap, max_gap_bytes=0, max_run_bytes=999)) == 2
    oversized = merge_expert_io_runs([ExpertSliceSpec("f", 10, 4096, 7, "big")], max_gap_bytes=0, max_run_bytes=1024)
    assert len(oversized) == 1 and oversized[0].length == 4096 and oversized[0].useful_bytes == 4096
    overlap = [ExpertSliceSpec(1, 250, 150, 2, "c"), ExpertSliceSpec(1, 100, 200, 0, "a"), ExpertSliceSpec(1, 150, 100, 1, "b")]
    runs_ov = merge_expert_io_runs(overlap, max_gap_bytes=0)
    assert len(runs_ov) == 1 and (runs_ov[0].offset, runs_ov[0].length, runs_ov[0].useful_bytes) == (100, 300, 300)
    zero_runs = merge_expert_io_runs([(0, 64, 0, 9, "empty")], max_gap_bytes=0)
    assert zero_runs[0].length == 0 and zero_runs[0].useful_bytes == 0
    mixed = merge_expert_io_runs([(0, 0, 64, 0, "t"), ("0", 0, 64, 1, "t")], max_gap_bytes=4096)
    assert len(mixed) == 2


def test_multi_file_and_execute_byte_exact() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        data_a = bytes(range(256)) * 4
        data_b = bytes((255 - (i % 256)) for i in range(1024))
        p_a, p_b = os.path.join(tmpdir, "a.bin"), os.path.join(tmpdir, "b.bin")
        _write_bytes(p_a, data_a)
        _write_bytes(p_b, data_b)
        fd_a, fd_b = os.open(p_a, os.O_RDONLY), os.open(p_b, os.O_RDONLY)
        try:
            slices = [ExpertSliceSpec("a", 200, 64, 0, "t0"), ExpertSliceSpec("a", 10, 32, 1, "t1"), ExpertSliceSpec("b", 500, 128, 2, "t2"), ExpertSliceSpec("b", 100, 64, 3, "t3")]
            for use_preadv in (True, False):
                for workers in (1, 2):
                    got = coalesce_and_read_slices(slices, {"a": fd_a, "b": fd_b}, max_gap_bytes=256, use_preadv=use_preadv, parallel_workers=workers)
                    assert (got[(0, "t0")], got[(1, "t1")], got[(2, "t2")], got[(3, "t3")]) == (data_a[200:264], data_a[10:42], data_b[500:628], data_b[100:164])
        finally:
            os.close(fd_a)
            os.close(fd_b)


def test_short_read_retry_and_premature_eof_pread_and_preadv() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        p = os.path.join(tmpdir, "data.bin")
        payload = b"abcdefghij"
        _write_bytes(p, payload)
        fd = os.open(p, os.O_RDONLY)
        try:
            orig_pread = os.pread
            calls = {"n": 0}
            def _partial_pread(target_fd: int, length: int, offset: int) -> bytes:
                calls["n"] += 1
                return orig_pread(target_fd, max(1, length // 2), offset)
            with patch.object(os, "pread", side_effect=_partial_pread):
                assert read_run_bytes(fd, 0, len(payload), use_preadv=False) == payload
            assert calls["n"] >= 2
            with patch.object(os, "pread", return_value=b""):
                with pytest.raises(OSError):
                    read_run_bytes(fd, 0, 4, use_preadv=False)

            if hasattr(os, "preadv"):
                orig_preadv = os.preadv
                pv_calls = {"n": 0}
                def _partial_preadv(target_fd: int, buffers: list, offset: int) -> int:
                    pv_calls["n"] += 1
                    mv = buffers[0]
                    take = min(3, len(mv))
                    return orig_preadv(target_fd, [mv[:take]], offset)
                with patch.object(os, "preadv", side_effect=_partial_preadv):
                    assert read_run_bytes(fd, 0, len(payload), use_preadv=True) == payload
                assert pv_calls["n"] >= 3
                with patch.object(os, "preadv", return_value=0):
                    with pytest.raises(OSError):
                        read_run_bytes(fd, 0, 4, use_preadv=True)
        finally:
            os.close(fd)


def test_duplicate_slice_conflicts_and_oob_placement() -> None:
    runs = merge_expert_io_runs([ExpertSliceSpec("f", 0, 4, 1, "dup"), ExpertSliceSpec("f", 4, 4, 1, "dup")], max_gap_bytes=64)
    with pytest.raises(ValueError):
        unpack_run_slices(runs[0], b"AAAAZZZZ")
    spec = ExpertSliceSpec("f", 0, 4, 1, "dup")
    oob_run = CoalescedIORun("f", 0, 4, (SlicePlacement(spec, 2, 4, 0),), 4, 0)
    with pytest.raises(ValueError):
        unpack_run_slices_by_index(oob_run, b"ABCD")
    r1 = CoalescedIORun("f", 0, 4, (SlicePlacement(spec, 0, 4, 0),), 4, 0)
    r2 = CoalescedIORun("f", 4, 4, (SlicePlacement(spec, 0, 4, 1),), 4, 0)
    with tempfile.TemporaryDirectory() as tmpdir:
        p = os.path.join(tmpdir, "dup.bin")
        _write_bytes(p, b"AAAAZZZZ")
        fd = os.open(p, os.O_RDONLY)
        try:
            with pytest.raises(ValueError):
                execute_coalesced_runs([r1, r2], {"f": fd}, use_preadv=False)
        finally:
            os.close(fd)


def test_randomized_fuzz_byte_exact() -> None:
    rng = random.Random(20270102)
    with tempfile.TemporaryDirectory() as tmpdir:
        file_ids = [0, 1, "shard_x"]
        fds, raw = {}, {}
        try:
            for fid in file_ids:
                p = os.path.join(tmpdir, f"{fid}.bin")
                buf = bytes(rng.randrange(0, 256) for _ in range(8192))
                _write_bytes(p, buf)
                fds[fid], raw[fid] = os.open(p, os.O_RDONLY), buf
            for trial in range(50):
                slices, expected = [], {}
                for i in range(16):
                    fid = rng.choice(file_ids)
                    buf = raw[fid]
                    off = rng.randrange(0, len(buf) - 1)
                    ln = rng.randrange(0, min(512, len(buf) - off))
                    spec = ExpertSliceSpec(fid, off, ln, trial * 100 + i, f"s_{i}")
                    slices.append(spec)
                    expected[(spec.expert_id, spec.tensor_name)] = buf[off : off + ln]
                runs = merge_expert_io_runs(slices, max_gap_bytes=rng.choice([0, 64, 512, 4096]), max_run_bytes=rng.choice([512, 2048, 16384]))
                assert execute_coalesced_runs(runs, fds, use_preadv=False, parallel_workers=2) == expected
        finally:
            for fd in fds.values():
                os.close(fd)


def test_benchmark_prefill_coalescing_and_validation() -> None:
    with pytest.raises(ValueError):
        benchmark_prefill_coalescing(syscall_latency_us=-1.0)
    with pytest.raises(ValueError):
        benchmark_prefill_coalescing(syscall_latency_us=float("nan"))
    with pytest.raises(ValueError):
        benchmark_prefill_coalescing(bandwidth_gb_s=0.0)
    with pytest.raises(ValueError):
        benchmark_prefill_coalescing(bandwidth_gb_s=float("inf"))
    zero_res = benchmark_prefill_coalescing(num_slices=4, slice_bytes=0, gap_bytes=0, repeats=1)
    assert zero_res.byte_exact_verified is True and zero_res.total_io_bytes == 0
    res = benchmark_prefill_coalescing(num_slices=32, slice_bytes=1024, gap_bytes=512, repeats=2)
    assert res.byte_exact_verified is True and 1 <= res.num_runs <= res.num_input_slices
    assert res.run_reduction_ratio >= 1.0 and res.read_amplification >= 1.0 and res.analytical_speedup >= 1.0
    assert res.evidence_kind == "analytical_and_synthetic_pread"
    stats = summarize_coalesced_runs(merge_expert_io_runs([ExpertSliceSpec("f", i * 1024, 512, i, f"t{i}") for i in range(4)], max_gap_bytes=1024))
    assert stats.num_runs == 1
