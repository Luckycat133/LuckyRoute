"""The transfer audit must reject incompatible schedules, layouts and traces."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import transfer_quality as trial, verification_quality as quality
from scripts import summarize_transfer_quality as tq


def _update_fingerprints(report, *extra):
    for path in (Path(quality.__file__), Path(trial.__file__), *extra):
        report["files"][path.name] = quality.digest(path.read_bytes())


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    # Borrow compatible geometry and exact self-comparisons, never report
    # these mocked rows as new evidence. Only files in tmp_path are written.
    src = trial.stress.THIRD
    counts_path = tmp_path_factory.mktemp("transfer") / "counts.npz"
    with np.load(src, allow_pickle=False) as archive:
        fields = dict(archive)
    np.savez(counts_path, **dict(fields, route_sha256="a"*64))
    plan, layouts = trial.plan_from_archive(counts_path)
    base = json.loads((tq.PRIMARY.parent / "verification_reference.json").read_text())
    for key in ("fixed_key_matching", "layout_for", "extra_masks_sha256_u8"):
        base.pop(key)
    _update_fingerprints(base, Path(trial.placement.__file__), Path(trial.priority.__file__))
    base["span_schedule"]["offset"] = trial.START
    base["span_sha256_le_i64"] = [quality.digest(str(i).encode()) for i in range(16)]
    rows = base["spans"]
    base["spans"] = [{"exact": row["exact"]} for row in rows]
    base["summary"] = quality.summarize(base["spans"], trial.LENGTH)
    report = copy.deepcopy(base)
    modules = (trial.stress, trial.tie_transfer, trial.placement_transfer, trial.paid_guard, trial.subset_guard)
    _update_fingerprints(report, counts_path, trial.stress.COUNTS, trial.stress.PILOT,
                         *(Path(m.__file__) for m in modules))
    report["span_schedule"].update(n_spans=trial.TEST_SPANS, offset=trial.START+trial.FIT_SPANS*trial.STRIDE)
    report["span_sha256_le_i64"] = base["span_sha256_le_i64"][trial.FIT_SPANS:]
    report["native_consistency_checks"] = 40 * trial.TEST_SPANS
    report["fixed_key_matching"] = plan
    report["target_sha256_le_i64"] = quality.digest(b"synthetic")
    report["extra_masks_sha256_u8"] = {n: quality.digest(m.tobytes()) for n, (m, _) in layouts.items()}
    report["layout_for"] = {n: n for n in layouts}
    report["spans"] = [
        {n: row["exact" if n == "exact" else "mass_guard"].copy() for n in (*trial.BASE, *layouts)}
        for row in rows[trial.FIT_SPANS:]
    ]
    report["summary"] = quality.summarize(report["spans"], trial.LENGTH)
    return base, report, counts_path


def test_mask_aliases(synthetic):
    probe, report, path = synthetic
    out = tq.summarize(probe, report, path)
    assert out["unique_policies"] == len(trial.BASE) + len(report["extra_masks_sha256_u8"])
    aliases = [c for c in out["comparisons"] if c["same_execution"]]
    assert aliases and all(c["rel_ppl_pct"] == 0. and c["cold_union_ratio"] == 1. for c in aliases)
    assert len(out["comparisons"]) == len(tq.PAIRS)


@pytest.mark.parametrize("fault,pattern", [
    ("suffix", "suffix"), ("mask", "mismatched mask"), ("native", "native control"),
    ("limit", "exceeds TV"), ("prior", "mismatched mask"),
])
def test_reject_stale(synthetic, fault, pattern):
    probe, report, path = copy.deepcopy(synthetic)
    if fault == "suffix":
        report["span_sha256_le_i64"].reverse()
    elif fault == "mask":
        report["extra_masks_sha256_u8"]["prior"] = "f" * 64
    elif fault == "native":
        report["spans"][0]["exact"]["nll"] += .001
    elif fault == "limit":
        report["spans"][0]["subset_frequency"]["max_gate_tv"] = report["tv_limit"] + .001
    else:
        report["fixed_key_matching"]["aliases"]["prior"] = "exact"
    report["summary"] = quality.summarize(report["spans"], trial.LENGTH)
    with pytest.raises(ValueError, match=pattern):
        tq.summarize(probe, report, path)


def test_count_consistency(synthetic, tmp_path):
    probe, report, path = synthetic
    bad = tmp_path / "counts.npz"
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    np.savez(bad, **dict(fields, counts=np.roll(fields["counts"], 1, axis=0)))
    with pytest.raises(ValueError, match="native counts disagree"):
        tq.summarize(probe, report, bad)
    with pytest.raises(ValueError, match="duplicate confirmation"):
        trial.plan_from_archive(trial.stress.THIRD)
