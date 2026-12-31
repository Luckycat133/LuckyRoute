"""A temporary server's base directory is insufficient to isolate expert warm starts."""
import copy
import hashlib
import json

import numpy as np
import pytest

from scripts import bench_vnext_e2e as bench, summarize_numeric as audit
from test_summarize_numeric import _startup


def test_hot_seed_isolated_repeatable_and_derived_from_training_counts(tmp_path):
    ambient = tmp_path/"user.json"
    ambient.write_text('{"unrelated": [1, 4, 2]}')
    frames = []
    for i in range(2):
        path = tmp_path/f"trial{i}"
        path.mkdir()
        env = {"OMLX_V41_HOT_MANIFEST": str(ambient), "OMLX_V41_HOT_SAVE": "1"}
        seed, raw = bench.isolate_hot_start(env, path, "deepseek_v41")
        assert seed.read_bytes() == raw and seed.parent == path
        assert env["OMLX_V41_HOT_SAVE"] == "0" and env["OMLX_V41_HOT_MANIFEST"] == str(seed.resolve())
        frames.append((seed, raw))
    assert frames[0][0] != frames[1][0] and frames[0][1] == frames[1][1]
    assert ambient.read_text() == '{"unrelated": [1, 4, 2]}'
    table = json.loads(frames[0][1])
    assert len(table) == 40
    with np.load(bench.REPO_ROOT/"artifacts/verification_grid.npz", allow_pickle=False) as grid:
        for lid, counts in enumerate(grid["train_counts"]):
            key = f"language_model.layers.{lid}.ffn.experts"
            assert table[key] == sorted(range(384), key=lambda j: (-int(counts[j]), j))
    assert hashlib.sha256(frames[0][1]).hexdigest() == _startup()["hot_start_sha256"]


def test_no_manifest_for_other_families(tmp_path):
    env = {}
    path, data = bench.isolate_hot_start(env, tmp_path, "other")
    assert path.read_bytes() == data == b"{}" and env["OMLX_V41_HOT_SAVE"] == "0"
    with pytest.raises(FileExistsError):
        bench.isolate_hot_start(env, tmp_path, "other")


def test_warmup_counts_are_required_and_checked():
    run = _startup()
    assert audit.check_start(run)["moe_misses"] == 2
    with pytest.raises(ValueError, match="hot expert"):
        audit.check_start(dict(run, hot_start_sha256="0"*64))
    with pytest.raises(ValueError, match="warm-up"):
        audit.check_start(dict(run, warmup_counts=[]))
    for mutation in (dict(moe_misses=True), dict(mtp_cycles=-1), dict(completion_tokens=13),
                     dict(text_sha16="missing"), dict(moe_hits=0, moe_misses=0)):
        with pytest.raises(ValueError, match="warm-up"):
            audit.check_start(dict(run, warmup_counts=[dict(run["warmup_counts"][0], **mutation)]))


def test_physical_initialization_and_logical_masks_are_separate():
    from scripts import audit_serving_start as start

    assert start.calibration() == dict(
        questions=24, tokens=2895, observed_positions=3511, distinct_block_requests=555413,
        logical_slots=7040, block_vs_token_replacements=117,
        block_replacements_from_previous=11, token_replacements_from_previous=12,
        token_count_l1=3236, block_count_l1=1929)


def test_excluded_warmups_need_not_be_identical():
    from scripts import audit_serving_start as start

    ref = start.numeric.runtime_manifest(b"profile")
    runs = [dict(mode=arm, **_startup()) for arm in ("one", "one", "two", "two")]
    runs[-1]["warmup_counts"][0]["moe_misses"] += 1
    group = dict(test=dict(manifest=ref, complete=True, runs=runs))
    audit_data = start.collect(group, ref["hot_start_sha256"])
    assert (audit_data["arms"], audit_data["repeated_groups"], audit_data["identical_groups"]) == (4, 2, 1)
    assert audit_data["excluded"]["test"]["two"] == dict(
        runs=2, stream_digests=1, distinct=2, miss_range=[2, 3])
    ref["sha256"][start.numeric.SERVING_PILOT.name] = "0"*64
    with pytest.raises(ValueError, match="inconsistent initialization"):
        start.collect(group, ref["hot_start_sha256"])


def _reference_manifest(include_extra=True):
    from scripts import audit_serving_start as start

    sha = dict(start.REFERENCE_CHECKPOINT_SHA256)
    sha["decode_moe.py"] = start.ENGINE_SHA256["decode_moe.py"]
    sha["moe_offload.py"] = start.ENGINE_SHA256["moe_offload.py"]
    if include_extra:
        sha["batch_generator.py"] = start.ENGINE_SHA256["batch_generator.py"]
        sha["mtp.py"] = start.ENGINE_SHA256["mtp.py"]
    return {
        "model": start.REQUIRED_MODEL,
        "versions": dict(start.REQUIRED_VERSIONS),
        "hardware": dict(start.REQUIRED_HARDWARE),
        "sha256": sha,
    }


def test_archived_reports_and_host_fingerprint_coverage():
    from scripts import audit_serving_start as start

    assert len(start.ARCHIVED_REPORTS) == 11
    assert len(start.SUPPLEMENTAL_REPORTS) == 6
    assert set(start.REPORTS) == set(start.ARCHIVED_REPORTS) | set(start.SUPPLEMENTAL_REPORTS)

    groups = {}
    total_runs = 0
    for name, (_, count) in start.ARCHIVED_REPORTS.items():
        include_extra = name in start.EXTRA_DIGEST_STUDIES
        groups[name] = {
            "manifest": _reference_manifest(include_extra=include_extra),
            "runs": [{"mode": "arm"}] * count,
        }
        total_runs += count

    assert total_runs == 265
    result = start.check_host_fingerprints(groups)
    expected_extra = sum(len(groups[key]["runs"]) for key in start.EXTRA_DIGEST_STUDIES)
    assert expected_extra == 151
    assert result["verified_studies"] == 11
    assert result["extra_digest_processes"] == 151 == expected_extra
    assert result["extra_digest_studies"] == list(start.EXTRA_DIGEST_STUDIES)
    assert result["engine_sha256"] == start.ENGINE_SHA256
    assert result["versions"] == start.REQUIRED_VERSIONS
    assert set(result["absent_extra_digest_studies"]) == set(start.ARCHIVED_REPORTS) - set(start.EXTRA_DIGEST_STUDIES)

    # Validated extra pair voluntarily present in an early study is counted as present
    voluntary_groups = copy.deepcopy(groups)
    voluntary_groups["repeated"]["manifest"] = _reference_manifest(include_extra=True)
    voluntary_result = start.check_host_fingerprints(voluntary_groups)
    assert voluntary_result["extra_digest_processes"] == 173
    assert voluntary_result["extra_digest_studies"] == ["repeated", *start.EXTRA_DIGEST_STUDIES]
    assert set(voluntary_result["absent_extra_digest_studies"]) == (
        set(start.ARCHIVED_REPORTS) - {"repeated"} - set(start.EXTRA_DIGEST_STUDIES)
    )

    # Reject altered version
    bad_ver = copy.deepcopy(groups)
    bad_ver["timed_eviction"] = {
        "manifest": {**_reference_manifest(True), "versions": {**start.REQUIRED_VERSIONS, "omlx": "0.8.5"}},
        "runs": [{"mode": "arm"}] * 36,
    }
    with pytest.raises(ValueError, match="version mismatch"):
        start.check_host_fingerprints(bad_ver)

    # Reject altered core engine hash
    bad_hash = copy.deepcopy(groups)
    bad_manifest = _reference_manifest(False)
    bad_manifest["sha256"]["decode_moe.py"] = "f" * 64
    bad_hash["repeated"] = {"manifest": bad_manifest, "runs": [{"mode": "arm"}] * 22}
    with pytest.raises(ValueError, match="engine digest mismatch"):
        start.check_host_fingerprints(bad_hash)

    # Reject missing required extra digests on late study
    missing_extra = copy.deepcopy(groups)
    missing_extra["forecast"] = {"manifest": _reference_manifest(False), "runs": [{"mode": "arm"}] * 36}
    with pytest.raises(ValueError, match="missing required extra engine digests"):
        start.check_host_fingerprints(missing_extra)

