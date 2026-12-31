#!/usr/bin/env python3
"""Strict CPU-only summarizer for paired teacher-forced quality reports."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import matched_quality, reference_quality, verification_quality as quality
from scripts import calibrate_cache_reference as cache_cal, calibrate_paid as paid_cal, match_verification as calibration
from luckyroute._safety import atomic_write_text

BOOT_SEED = 702
BOOT_REPS = 10000
PRIMARY_PAIRS = (("prefix", "single"), ("prefix", "uniform"), ("mass_guard", "uniform"))
REFERENCE_PAIRS = (
    ("paid", "mass_guard"),
    ("paid_match", "mass_guard"),
    ("paid_match", "max_rank"),
    ("paid_match", "cache_prior"),
    ("paid_match", "uniform_match_recover"),
    ("mass_guard", "max_rank"),
    ("mass_guard", "cache_prior"),
    ("mass_guard", "uniform_match_recover"),
    ("max_rank", "cache_prior"),
)
MATCHED_PAIRS = (
    ("uniform_recover", "uniform"),
    ("uniform_match_recover", "uniform_match"),
    ("mass_match", "uniform"),
    ("mass_match", "uniform_recover"),
    ("mass_guard", "uniform_match"),
    ("mass_guard", "uniform_match_recover"),
    ("block_prefix", "block_single"),
    ("block_mass_guard", "mass_guard"),
    ("block_mass_guard", "token_mass_guard"),
    ("block_mass_guard", "block_uniform"),
    ("block_uniform", "uniform"),
    ("block_uniform", "token_uniform"),
    ("block_uniform_recover", "block_uniform"),
    ("block_prefix", "block_uniform"),
    ("block_mass_guard", "block_prefix"),
    ("block_mass_guard", "block_uniform_recover"),
    ("block_mass_guard", "uniform"),
    ("token_mass_guard", "mass_guard"),
    ("token_uniform", "uniform"),
)


# A sum of individually normalized float32 probabilities can round to
# the next float above one when the two supports are disjoint. Keep that
# raw value, without relaxing any policy-specific TV ceiling.
_UNIT_TV_UPPER = float(np.nextafter(np.float32(1), np.float32(2)))


def _check_geometry(row: dict, modes: tuple[str, ...], length: int, tau: float, *,
                    layers: int = 40, k: int = quality.K, vocab: int = 129280) -> None:
    if set(row) != set(modes):
        raise ValueError("unexpected or duplicate modes in span")
    for mode in modes:
        m = row[mode]
        for key in ("nll", "kl", "gate_tv", "max_gate_tv"):
            if type(m[key]) not in (float, int) or not np.isfinite(m[key]):
                raise ValueError(f"nonfinite {key} for {mode}")
        for key in ("top1", "cold_union", "cold_assignments"):
            if isinstance(m[key], bool) or not isinstance(m[key], int) or m[key] < 0:
                raise ValueError(f"invalid {key} for {mode}")
        if (m["top1"] > length or m["vocab"] != vocab or m["nll"] < 0 or m["kl"] < -1e-4
                or not 0 < m["cold_union"] <= m["cold_assignments"] <= layers*length*k
                or m["cold_assignments"] > quality.WIDTH*m["cold_union"]):
            raise ValueError(f"invalid count geometry for {mode}")
        if not (0 <= m["gate_tv"] <= m["max_gate_tv"] + 2e-6 and 0 <= m["max_gate_tv"] <= _UNIT_TV_UPPER
                and m["gate_tv"] <= _UNIT_TV_UPPER):
            raise ValueError(f"gate_tv out of bounds for {mode}")
    exact = row["exact"]
    if exact["top1"] != length or abs(exact["kl"]) > 1e-7:
        raise ValueError("exact self-consistency check failed")
    for mode in row:
        if mode.endswith("mass_guard") and row[mode]["max_gate_tv"] > tau + 2e-6:
            raise ValueError("mass_guard limit exceeded")


def validate_report(report: dict, expected_modes: tuple[str, ...], offset: int, stride: int,
                    expected_tau: float, expected_mask_sha: str, expected_slots: int,
                    *, n_spans: int = 16) -> tuple[list[dict], int]:
    if report.get("complete") is not True:
        raise ValueError("incomplete run")
    sched = report.get("span_schedule", {})
    if (sched.get("n_spans"), sched.get("length"), sched.get("offset"), sched.get("stride")) != (n_spans, 512, offset, stride):
        raise ValueError("schedule mismatch")
    if report.get("model") != "DeepSeek-V4.1" or report.get("width") != 8 or report.get("top_k") != 6:
        raise ValueError("model/width/top_k mismatch")
    if report.get("mask_sha256_u8") != expected_mask_sha or report.get("logical_resident_slots") != expected_slots:
        raise ValueError("mask digest or resident slots mismatch")
    if (report.get("native_consistency_checks") != 40*n_spans or report.get("uniform_penalty") != quality.UNIFORM_DELTA
            or report.get("physical_offload_fraction") != quality.RESIDENT_FRACTION
            or report.get("bootstrap") != {"unit": "span", "replicates": BOOT_REPS, "seed": BOOT_SEED}):
        raise ValueError("missing native checks or inconsistent controls")
    if (any(not re.fullmatch(r"[a-f0-9]{64}", report.get(name, ""))
            for name in ("text_sha256", "target_sha256_le_i64")) or report.get("tv_limit") != expected_tau):
        raise ValueError("text hash or tv_limit mismatch")
    spans = report.get("spans")
    if not isinstance(spans, list) or len(spans) != n_spans:
        raise ValueError(f"expected exactly {n_spans} spans")
    length = int(sched["length"])
    for row in spans:
        _check_geometry(row, expected_modes, length, expected_tau)
    checked_summary(spans, length, report.get("summary", {}))
    return spans, length


def checked_summary(spans: list[dict], length: int, cached: dict) -> dict:
    recomputed = quality.summarize(spans, length)
    if (set(cached) != set(recomputed) or any(
            set(cached[k]) != set(values) or any(
                np.shape(cached[k][n]) != np.shape(v)
                or not np.allclose(cached[k][n], v, rtol=1e-12, atol=1e-12)
                for n, v in values.items())
            for k, values in recomputed.items())):
        raise ValueError("tampered or stale summary")
    return recomputed


def paired_bootstrap(spans: list[dict], candidate: str, control: str) -> dict:
    n = len(spans)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_REPS, n))
    cand_nll = np.asarray([s[candidate]["nll"] for s in spans], dtype=np.float64)
    ctrl_nll = np.asarray([s[control]["nll"] for s in spans], dtype=np.float64)
    cand_kl = np.asarray([s[candidate]["kl"] for s in spans], dtype=np.float64)
    ctrl_kl = np.asarray([s[control]["kl"] for s in spans], dtype=np.float64)
    cand_u = np.asarray([s[candidate]["cold_union"] for s in spans], dtype=np.float64)
    ctrl_u = np.asarray([s[control]["cold_union"] for s in spans], dtype=np.float64)
    nll_diff = cand_nll - ctrl_nll
    kl_diff = cand_kl - ctrl_kl
    boot_ppl = 100.0 * np.expm1(nll_diff[idx].mean(axis=1))
    boot_kl = kl_diff[idx].mean(axis=1)
    boot_ratio = cand_u[idx].sum(axis=1) / ctrl_u[idx].sum(axis=1)
    return {
        "candidate": candidate,
        "control": control,
        "rel_ppl_pct": float(100.0 * np.expm1(nll_diff.mean())),
        "rel_ppl_pct_ci95": np.percentile(boot_ppl, [2.5, 97.5]).tolist(),
        "kl_diff": float(kl_diff.mean()),
        "kl_diff_ci95": np.percentile(boot_kl, [2.5, 97.5]).tolist(),
        "cold_union_ratio": float(cand_u.sum() / ctrl_u.sum()),
        "cold_union_ratio_ci95": np.percentile(boot_ratio, [2.5, 97.5]).tolist(),
    }


def summarize_paired(primary: dict, matched: dict, reference: dict | None = None) -> dict:
    masks, _, _ = quality.masks_and_penalties()
    mask_sha = quality.digest(masks.tobytes())
    slots = int(masks.sum())
    tau = float(quality.mass_threshold())
    p_spans, p_len = validate_report(primary, quality.MODES, 8192, 8192, tau, mask_sha, slots)
    m_spans, m_len = validate_report(matched, matched_quality.MODES, 12288, 8192, tau, mask_sha, slots)
    reports = [primary, matched] if reference is None else [primary, matched, reference]
    expected_plan = calibration.read()
    for other in reports[1:]:
        for name in ("dataset", "hardware", "versions", "text_sha256"):
            if primary[name] != other[name]:
                raise ValueError(f"{name} mismatch across reports")
        for name in ("tokenizer.json", "model.safetensors.index.json", "config.json",
                     "mass_guard.py", "replay_verification.py"):
            if primary["files"][name] != other["files"][name]:
                raise ValueError("inconsistent model or routing source")
    if len({r["target_sha256_le_i64"] for r in reports}) != len(reports):
        raise ValueError("repeated targets")
    for report in reports:
        for path in [quality.PROFILE, quality.GRID, quality.HEAD, quality.THRESHOLDS]:
            if report["files"].get(path.name) != quality.digest(path.read_bytes()):
                raise ValueError("mismatched policy input")
    with np.load(calibration.ARTIFACT, allow_pickle=False) as data:
        if (primary["text_sha256"] != str(data["text_sha256"]) or
                quality.digest(calibration.ARTIFACT.read_bytes()) != matched["files"][calibration.ARTIFACT.name]):
            raise ValueError("different corpus or matching archive")
    if matched.get("fixed_key_matching") != expected_plan:
        raise ValueError("matched fixed_key_matching does not match calibration.read()")
    for row in m_spans:
        if row["mass_match"]["max_gate_tv"] > expected_plan["mass_match"]["tau"] + 2e-6:
            raise ValueError("mass_match limit exceeded")
    local_masks_sha = {k: quality.digest(m.tobytes()) for k, (m, _) in matched_quality.local_layouts().items()}
    if (matched.get("extra_masks_sha256_u8") != local_masks_sha
            or matched.get("layout_for") != matched_quality.LOCAL_MODES):
        raise ValueError("local masks digest mismatch")
    def section(spans, length, pairs):
        return {"aggregates": quality.summarize(spans, length),
                "comparisons": [paired_bootstrap(spans, c, b) for c, b in pairs]}

    out = {
        "descriptive_only": True,
        "note": "Paired span bootstrap intervals are descriptive and unadjusted across contrasts.",
        "bootstrap": {"unit": "span", "replicates": BOOT_REPS, "seed": BOOT_SEED, "equal_spans": True},
        "primary": section(p_spans, p_len, PRIMARY_PAIRS),
        "matched": section(m_spans, m_len, MATCHED_PAIRS),
    }
    if reference is not None:
        ref_plan, _ = reference_quality.comparison()
        for path in (calibration.ARTIFACT, paid_cal.SWEEP, cache_cal.PATH):
            if reference["files"].get(path.name) != quality.digest(path.read_bytes()):
                raise ValueError("mismatched calibration input")
        if reference.get("fixed_key_matching") != ref_plan:
            raise ValueError("reference fixed_key_matching mismatch")
        if (reference.get("layout_for") != {"cache_prior": "range_boost"}
                or reference.get("extra_masks_sha256_u8") != {"range_boost": mask_sha}):
            raise ValueError("reference masks digest mismatch")
        r_spans, r_len = validate_report(reference, reference_quality.MODES, 10240, 8192, tau, mask_sha, slots)
        for row in r_spans:
            for name, limit in (("paid", tau), ("paid_match", ref_plan["paid_match"]["tau"])):
                if row[name]["max_gate_tv"] > limit + 2e-6:
                    raise ValueError(f"{name} limit exceeded")
        out["reference"] = section(r_spans, r_len, REFERENCE_PAIRS)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary", type=Path, default=ROOT / "benchmarks/results/verification_quality.json")
    ap.add_argument("--matched", type=Path, default=ROOT / "benchmarks/results/verification_matched.json")
    ap.add_argument("--reference", type=Path, default=ROOT / "benchmarks/results/verification_reference.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    payload = json.dumps(
        summarize_paired(*(json.loads(path.read_text()) for path in (args.primary, args.matched, args.reference))),
        indent=2,
        allow_nan=False,
    ) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        atomic_write_text(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
