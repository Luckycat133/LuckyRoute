from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import matched_quality, reference_quality, verification_quality as quality
from scripts import calibrate_cache_reference as cache_cal, calibrate_paid as paid_cal, match_verification as calibration, summarize_quality as sq


def _make_report(modes: tuple[str, ...], offset: int, mask_sha: str,
                 slots: int, tau: float, plan: dict | None = None, union_scale: float = 1.0) -> dict:
    spans = []
    for i in range(16):
        row = {}
        for mode in modes:
            nll = 1.8 + 0.01 * i + (0.05 if mode != "exact" else 0.0)
            kl = 0.0 if mode == "exact" else 0.12
            top1 = 512 if mode == "exact" else 450
            base_u = 20000 + i * 100
            cold_u = base_u if mode == "exact" else int(round(base_u * union_scale))
            tv = 0.0 if mode == "exact" else min(tau, 0.15)
            row[mode] = {
                "nll": nll,
                "kl": kl,
                "top1": top1,
                "cold_union": cold_u,
                "cold_assignments": cold_u * 2,
                "gate_tv": tv,
                "max_gate_tv": tv,
                "vocab": 129280,
            }
        spans.append(row)
    # Reuse the frozen provenance and fabricate only measured rows.
    report = json.loads((ROOT / "benchmarks/results/verification_quality.json").read_text())
    report.update({
        "target_sha256_le_i64": quality.digest(str(offset).encode()),
        "complete": True,
        "model": "DeepSeek-V4.1",
        "width": 8,
        "top_k": 6,
        "mask_sha256_u8": mask_sha,
        "logical_resident_slots": slots,
        "tv_limit": tau,
        "span_schedule": {"n_spans": 16, "length": 512, "offset": offset, "stride": 8192},
        "spans": spans,
        "summary": quality.summarize(spans, 512),
    })
    if plan is not None:
        report["layout_for"] = matched_quality.LOCAL_MODES
        report["files"][calibration.ARTIFACT.name] = quality.digest(calibration.ARTIFACT.read_bytes())
        report["extra_masks_sha256_u8"] = {
            k: quality.digest(m.tobytes()) for k, (m, _) in matched_quality.local_layouts().items()
        }
        report["fixed_key_matching"] = plan
    return report


def test_paired_bootstrap_known_ratio_and_tamper_detection() -> None:
    masks, _, _ = quality.masks_and_penalties()
    mask_sha = quality.digest(masks.tobytes())
    slots = int(masks.sum())
    tau = float(quality.mass_threshold())
    plan = calibration.read()
    primary = _make_report(quality.MODES, 8192, mask_sha, slots, tau)
    matched = _make_report(matched_quality.MODES, 12288, mask_sha, slots, tau, plan=plan, union_scale=0.5)

    out = sq.summarize_paired(primary, matched)
    assert out["descriptive_only"] is True
    assert len(out["primary"]["comparisons"]) == len(sq.PRIMARY_PAIRS)
    assert len(out["matched"]["comparisons"]) == len(sq.MATCHED_PAIRS)

    by_pair = {(c["candidate"], c["control"]): c for c in out["matched"]["comparisons"]}
    ratio_item = by_pair[("uniform_recover", "uniform")]
    assert ratio_item["cold_union_ratio"] == pytest.approx(1.0)
    assert ratio_item["cold_union_ratio_ci95"][0] <= 1.0 <= ratio_item["cold_union_ratio_ci95"][1]

    tampered = copy.deepcopy(primary)
    tampered["summary"]["exact"]["ppl"] += 1.0
    with pytest.raises(ValueError, match="tampered or stale summary"):
        sq.summarize_paired(tampered, matched)
    for key, bad in (("native_consistency_checks", 639), ("layout_for", {}),
                     ("extra_masks_sha256_u8", {}), ("fixed_key_matching", {})):
        with pytest.raises(ValueError):
            sq.summarize_paired(primary, dict(matched, **{key: bad}))


def _make_reference_report(mask_sha: str, tau: float) -> dict:
    ref_plan, (ref_mask, _) = reference_quality.comparison()
    report = _make_report(reference_quality.MODES, 10240, mask_sha, 7040, tau, plan=ref_plan)
    report["layout_for"] = {"cache_prior": "range_boost"}
    report["extra_masks_sha256_u8"] = {"range_boost": quality.digest(ref_mask.tobytes())}
    for path in (paid_cal.SWEEP, cache_cal.PATH):
        report["files"][path.name] = quality.digest(path.read_bytes())
    return report


def test_reference_study_contrasts_and_validation() -> None:
    masks, _, _ = quality.masks_and_penalties()
    mask_sha = quality.digest(masks.tobytes())
    slots = int(masks.sum())
    tau = float(quality.mass_threshold())
    plan = calibration.read()
    primary = _make_report(quality.MODES, 8192, mask_sha, slots, tau)
    matched = _make_report(matched_quality.MODES, 12288, mask_sha, slots, tau, plan=plan, union_scale=0.5)
    reference = _make_reference_report(mask_sha, tau)

    without_ref = sq.summarize_paired(primary, matched)
    assert "reference" not in without_ref

    with_ref = sq.summarize_paired(primary, matched, reference=reference)
    assert "reference" in with_ref
    pairs = {(c["candidate"], c["control"]) for c in with_ref["reference"]["comparisons"]}
    assert pairs == set(sq.REFERENCE_PAIRS)

    bad_targets = copy.deepcopy(reference)
    bad_targets["target_sha256_le_i64"] = matched["target_sha256_le_i64"]
    with pytest.raises(ValueError, match="repeated targets"):
        sq.summarize_paired(primary, matched, reference=bad_targets)

    bad_plan = copy.deepcopy(reference)
    bad_plan["fixed_key_matching"] = {}
    with pytest.raises(ValueError, match="fixed_key_matching"):
        sq.summarize_paired(primary, matched, reference=bad_plan)

    bad_layout = copy.deepcopy(reference)
    bad_layout["layout_for"] = {}
    with pytest.raises(ValueError, match="masks digest"):
        sq.summarize_paired(primary, matched, reference=bad_layout)

    bad_artifact = copy.deepcopy(reference)
    bad_artifact["files"][paid_cal.SWEEP.name] = "0" * 64
    with pytest.raises(ValueError, match="calibration input"):
        sq.summarize_paired(primary, matched, reference=bad_artifact)

    bad_paid_tv = copy.deepcopy(reference)
    bad_paid_tv["spans"][0]["paid"]["max_gate_tv"] = tau + 0.01
    bad_paid_tv["summary"] = quality.summarize(bad_paid_tv["spans"], 512)
    with pytest.raises(ValueError, match="paid limit exceeded"):
        sq.summarize_paired(primary, matched, reference=bad_paid_tv)


def test_float32_disjoint_projection_and_tv_limits():
    import numpy as np
    from luckyroute.mixture_projection import coefficients

    # This disjoint support sums the six normalized native weights again.
    # IEEE float32 addition rounds the resulting TV up by one step.
    x = np.arange(6)[None, :]
    scores = np.array([[7, 18, 10, 11, 6, 8]+[1]*6], "f")
    _, tv = coefficients(x, scores, x+6)
    next_one = float(np.nextafter(np.float32(1), np.float32(2)))
    assert abs(float(tv[0])-1.) <= next_one-1.
    base = dict(nll=1., kl=0., top1=512, cold_union=100, cold_assignments=100,
                gate_tv=0., max_gate_tv=0., vocab=129280)
    row = {"exact": base, "projected": dict(base, max_gate_tv=next_one)}
    sq._check_geometry(row, tuple(row), 512, .235)
    assert row["projected"]["max_gate_tv"] == next_one
    for field in ("gate_tv", "max_gate_tv"):
        bad = copy.deepcopy(row)
        bad["projected"][field] = float(np.nextafter(np.float32(next_one), np.float32(2)))
        with pytest.raises(ValueError, match="gate_tv"):
            sq._check_geometry(bad, tuple(bad), 512, .235)
    capped = {"exact": base, "mass_guard": dict(base, max_gate_tv=.235003)}
    with pytest.raises(ValueError, match="limit exceeded"):
        sq._check_geometry(capped, tuple(capped), 512, .235)
