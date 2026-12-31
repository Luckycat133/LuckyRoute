from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import lookahead_quality as la
from benchmarks import staging_quality as sq
from scripts import summarize_staging as rs

DEV_PATH = ROOT / "benchmarks/results/staging_development.json"


def _rows_for_mode(dev: dict, mode: str) -> list[dict]:
    return [dict(r, per_span=[dict(sp) for sp in r["per_span"]], totals=dict(r["totals"])) for r in dev["policies"][mode]]


def test_dev_totals_and_verification() -> None:
    dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    policies = {f"{c}:{m}": _rows_for_mode(dev, m) for c in sq.CORPORA for m in ("exact", "mass_guard")}
    for rows in policies.values():
        assert len(rows) == 36
        rs.check_totals(rows)
    rs._verify_development(dev, policies)

    bad_cal = {k: [dict(r) for r in v] for k, v in policies.items()}
    bad_cal["math:exact"][0]["calibration"] = "forged"
    with pytest.raises(ValueError, match="dev replay mismatch"):
        rs._verify_development(dev, bad_cal)

    bad_dig = dict(dev, digests=dict(dev["digests"], **{"staging_quality.json": "0" * 64}))
    with pytest.raises(ValueError, match="dev digests mismatch"):
        rs._verify_development(bad_dig, policies)

    rows_waste = _rows_for_mode(dev, "exact")
    rows_waste[0]["per_span"][0]["wasted"] = rows_waste[0]["per_span"][0]["demand"] * 5 // 100 + 1
    with pytest.raises(ValueError, match="invalid wasted"):
        rs.check_totals(rows_waste)

    rows_tot = _rows_for_mode(dev, "exact")
    rows_tot[0]["totals"]["covered"] += 1
    with pytest.raises(ValueError, match="arithmetic totals mismatch"):
        rs.check_totals(rows_tot)

    rows_dup = _rows_for_mode(dev, "exact")
    rows_dup[-1] = dict(rows_dup[0])
    with pytest.raises(ValueError, match="36 unique"):
        rs.check_totals(rows_dup)

    with pytest.raises(ValueError, match="expected 36 rows"):
        rs.check_totals(rows_dup[:-1])


def test_compare_rows_scale_ci_ties() -> None:
    def make_row(ranker: str, covs: list[int], wastes: list[int]) -> dict:
        return {
            "slots": 8, "ranker": ranker, "cutoff_rule": "a_audit",
            "per_span": [{"demand": 100, "covered": c, "wasted": w, "withheld": 0} for c, w in zip(covs, wastes)],
        }
    base_cov = [10] * 12
    rows = [
        make_row("selective", base_cov, [1] * 12),
        make_row("context", [c + (1 if i % 2 == 0 else -1) for i, c in enumerate(base_cov)], [5] * 12),
        make_row("additive", [c + 2 for c in base_cov], [0] * 12),
    ]
    out = rs._compare_rows(rows, slots=8, primary=True)
    by_c = {r["contrast"]: r for r in out}
    add = by_c["additive_minus_selective"]
    assert add["primary"] is True and add["sum_delta_covered"] == 24 and add["sum_delta_wasted"] == -12
    assert add["delta_covered_ci95"] == [24.0, 24.0] and add["secondary_net_0_5h_minus_w"] == 24.0
    ctx = by_c["context_minus_selective"]
    assert ctx["wins"] == 6 and ctx["losses"] == 6 and ctx["ties"] == 0


def test_validate_and_unpack_archive_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(la, "L", 2)
    monkeypatch.setattr(la, "K", 1)
    monkeypatch.setattr(la, "E", 8)
    monkeypatch.setattr(la, "W", 1)
    monkeypatch.setattr(la.hist, "BLOCKS", 1)
    n_c, n_m, n_w = len(sq.CORPORA), len(la.MODES), sq.WINDOWS
    spans = np.array([[hashlib.sha256(f"{c}-{i}".encode()).hexdigest() for i in range(n_w)] for c in sq.CORPORA])
    initial = np.zeros((2, 8), dtype=bool)
    demand_bits = np.zeros((n_c, n_m, n_w, 1, 2, 8), dtype=bool)
    demand_bits[..., 0] = True
    pred_bits = np.zeros((n_c, n_m, n_w, 1, 1, 8), dtype=bool)
    pred_bits[..., 0] = True
    cold_u = int((demand_bits[0, 0, 0] & ~initial).sum())
    report = {
        "corpora": {
            c: [
                {"span_sha256": spans[ci, w], "scores": {m: {"cold_union": cold_u} for m in la.MODES}}
                for w in range(n_w)
            ]
            for ci, c in enumerate(sq.CORPORA)
        }
    }
    n_pred = int(pred_bits.sum())
    count = np.ones(n_pred, dtype=np.uint8)
    dense_margin = np.full(pred_bits.shape, -3, dtype=np.int8)
    dense_margin[:, 0] = 2
    margin = dense_margin[pred_bits]

    def save(name: str, *, count: np.ndarray = count, margin: np.ndarray = margin) -> Path:
        archive = tmp_path / name
        np.savez(
            archive,
            corpora=np.array(sq.CORPORA),
            modes=np.array(la.MODES),
            spans=spans,
            demand=np.packbits(demand_bits.view(np.uint8), axis=-1),
            predicted=np.packbits(pred_bits.view(np.uint8), axis=-1),
            count=count,
            margin=margin,
        )
        return archive

    archive = save("syn.npz")
    dem, votes, gaps, out_spans = rs._validate_and_unpack_archive(archive, report, initial)
    assert dem.shape == demand_bits.shape and votes.sum() == n_pred and out_spans.tolist() == spans.tolist()
    assert np.all(gaps[:, 1][pred_bits[:, 1]] == -3)
    assert np.all(gaps[:, 0][pred_bits[:, 0]] == 2)

    bad_margin = margin.copy()
    bad_margin[0] = -1
    with pytest.raises(ValueError, match="negative margin on exact step-0"):
        rs._validate_and_unpack_archive(save("bad_m.npz", margin=bad_margin), report, initial)

    bad_count_len = np.ones(n_pred + 1, dtype=np.uint8)
    with pytest.raises(ValueError, match="sparse count/margin shape or dtype mismatch"):
        rs._validate_and_unpack_archive(save("bad_c_len.npz", count=bad_count_len), report, initial)

    bad_count = count.copy()
    bad_count[0] = 2
    with pytest.raises(ValueError, match="vote sum invariant"):
        rs._validate_and_unpack_archive(save("bad_c.npz", count=bad_count), report, initial)

    report_cold = copy.deepcopy(report)
    report_cold["corpora"][sq.CORPORA[0]][0]["scores"][la.MODES[0]]["cold_union"] += 1
    with pytest.raises(ValueError, match="cold_union mismatch"):
        rs._validate_and_unpack_archive(archive, report_cold, initial)

    initial_cold = initial.copy()
    initial_cold[0, 1] = True
    demand_forged = demand_bits.copy()
    demand_forged[0, 0, 0, 0, 0, 0] = False
    demand_forged[0, 0, 0, 0, 0, 1] = True
    archive_forged_d = tmp_path / "forged_cold_u.npz"
    np.savez(
        archive_forged_d,
        corpora=np.array(sq.CORPORA),
        modes=np.array(la.MODES),
        spans=spans,
        demand=np.packbits(demand_forged.view(np.uint8), axis=-1),
        predicted=np.packbits(pred_bits.view(np.uint8), axis=-1),
        count=count,
        margin=margin,
    )
    with pytest.raises(ValueError, match="cold_union mismatch"):
        rs._validate_and_unpack_archive(archive_forged_d, report, initial_cold)


def _make_valid_report_and_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, dict, Path, Path]:
    plan = sq.read_plan(sq.PLAN)
    sub_ref = ROOT / "benchmarks/results/substitute_quality.json"
    ref_data = json.loads(sub_ref.read_text(encoding="utf-8"))
    expected_sources = {
        **sq._staging_sources(),
        **sq.sub.sources(),
        Path(sq.__file__).name: hashlib.sha256(Path(sq.__file__).read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(la, "L", 2)
    monkeypatch.setattr(la, "K", 1)
    monkeypatch.setattr(la, "E", 8)
    monkeypatch.setattr(la, "W", 1)
    monkeypatch.setattr(la.hist, "BLOCKS", 1)
    n_c, n_m, n_w = len(sq.CORPORA), len(la.MODES), sq.WINDOWS
    spans = np.array([[w["span_sha256"] for w in plan["corpora"][c]["windows"]] for c in sq.CORPORA])
    initial = np.zeros((2, 8), dtype=bool)
    demand_bits = np.zeros((n_c, n_m, n_w, 1, 2, 8), dtype=bool)
    demand_bits[..., 0] = True
    pred_bits = np.zeros((n_c, n_m, n_w, 1, 1, 8), dtype=bool)
    pred_bits[..., 0] = True
    cold_u = int((demand_bits[0, 0, 0] & ~initial).sum())
    n_pred = int(pred_bits.sum())
    archive_path = tmp_path / "staging.npz"
    np.savez(
        archive_path,
        corpora=np.array(sq.CORPORA),
        modes=np.array(la.MODES),
        spans=spans,
        demand=np.packbits(demand_bits.view(np.uint8), axis=-1),
        predicted=np.packbits(pred_bits.view(np.uint8), axis=-1),
        count=np.ones(n_pred, dtype=np.uint8),
        margin=np.zeros(n_pred, dtype=np.int8),
    )
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    plan_sha = hashlib.sha256(sq.PLAN.read_bytes()).hexdigest()
    corpora_rep = {}
    for ci, cname in enumerate(sq.CORPORA):
        rows = []
        for wi in range(n_w):
            scores = {
                "exact": {"nll": 1.0, "kl": 0.0, "top1": la.T, "max_gate_tv": 0.0, "cold_union": cold_u, "extra": 0.5},
                "mass_guard": {"nll": 1.1, "kl": 0.01, "top1": la.T - 1, "max_gate_tv": 1e-4, "cold_union": cold_u, "extra": 0.25},
            }
            rows.append({"span_sha256": spans[ci, wi], "native_checks": la.L, "scores": scores})
        corpora_rep[cname] = rows
    report = {
        "complete": True,
        "evidence_scope": "live_mlx_teacher_forced_lookahead_staging_capture",
        "plan_sha256": plan_sha,
        "archive_sha256": archive_sha,
        "sources": expected_sources,
        "primary": plan["primary"],
        "model": ref_data.get("model"),
        "hardware": ref_data.get("hardware"),
        "versions": ref_data.get("versions"),
        "physical_fraction": ref_data.get("physical_fraction"),
        "model_files": ref_data.get("model_files"),
        "hot_start_sha256": ref_data.get("hot_start_sha256"),
        "corpora": corpora_rep,
    }
    return report, plan, archive_path, sq.PLAN


def test_validate_report_success_and_mutations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report, plan, archive_path, _ = _make_valid_report_and_archive(tmp_path, monkeypatch)
    rs._validate_report(report, archive_path, plan)

    forged_plan = copy.deepcopy(plan)
    forged_plan["width"] = -1
    with pytest.raises(ValueError, match="plan mismatch against frozen plan"):
        rs._validate_report(report, archive_path, forged_plan)

    bad_scope = copy.deepcopy(report)
    bad_scope["evidence_scope"] = "cpu_sim"
    with pytest.raises(ValueError, match="evidence_scope mismatch"):
        rs._validate_report(bad_scope, archive_path, plan)

    bad_sources = copy.deepcopy(report)
    bad_sources["sources"]["extra_key"] = "0" * 64
    with pytest.raises(ValueError, match="source keys mismatch"):
        rs._validate_report(bad_sources, archive_path, plan)

    bad_bool_top1 = copy.deepcopy(report)
    bad_bool_top1["corpora"]["math"][0]["scores"]["mass_guard"]["top1"] = True
    with pytest.raises(ValueError, match="invalid top1"):
        rs._validate_report(bad_bool_top1, archive_path, plan)

    bad_tv_neg = copy.deepcopy(report)
    bad_tv_neg["corpora"]["math"][0]["scores"]["mass_guard"]["max_gate_tv"] = -1e-4
    with pytest.raises(ValueError, match="max_gate_tv out of bounds"):
        rs._validate_report(bad_tv_neg, archive_path, plan)

    bad_exact_tv = copy.deepcopy(report)
    bad_exact_tv["corpora"]["math"][0]["scores"]["exact"]["max_gate_tv"] = 1e-3
    with pytest.raises(ValueError, match="exact mode invariants violated"):
        rs._validate_report(bad_exact_tv, archive_path, plan)

    bad_kl = copy.deepcopy(report)
    bad_kl["corpora"]["math"][0]["scores"]["mass_guard"]["kl"] = -1.0
    with pytest.raises(ValueError, match="negative KL exceeds tolerance"):
        rs._validate_report(bad_kl, archive_path, plan)

    bad_extra = copy.deepcopy(report)
    bad_extra["corpora"]["math"][0]["scores"]["mass_guard"]["extra"] = True
    with pytest.raises(ValueError, match="invalid extra score metric"):
        rs._validate_report(bad_extra, archive_path, plan)
