#!/usr/bin/env python3
"""CPU-only validator and summary generator for staging quality reports and archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import lookahead_quality as la
from benchmarks import staging_quality as sq
from benchmarks import substitute_quality as sub
from luckyroute._safety import atomic_write_text
from scripts import replay_staging as rs

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SUB_REF_SHA = "db2b74f522cf6aed9093d700d46fc6441bca79c280a9ac76abbcf9ec0e65c64c"
DEV_PATH = ROOT / "benchmarks/results/staging_development.json"
BOOTSTRAP_SEED = 711
BOOTSTRAP_REPS = 10000


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_report(report: Dict[str, Any], archive_path: Path, plan: Dict[str, Any]) -> None:
    if report.get("complete") is not True:
        raise ValueError("report complete must be True")
    if report.get("evidence_scope") != "live_mlx_teacher_forced_lookahead_staging_capture":
        raise ValueError("report evidence_scope mismatch")
    frozen_plan = sq.read_plan(sq.PLAN)
    if plan != frozen_plan:
        raise ValueError("plan mismatch against frozen plan")
    plan_sha = _sha_file(Path(sq.PLAN))
    if report.get("plan_sha256") != plan_sha:
        raise ValueError("report plan_sha256 mismatch")
    archive_sha = _sha_file(archive_path)
    if report.get("archive_sha256") != archive_sha:
        raise ValueError("report archive_sha256 mismatch")
    expected_sources = {
        **sq._staging_sources(),
        **sub.sources(),
        Path(sq.__file__).name: _sha_file(Path(sq.__file__)),
    }
    sources = report.get("sources")
    if not isinstance(sources, dict) or set(sources.keys()) != set(expected_sources.keys()):
        raise ValueError("source keys mismatch")
    for k, v in expected_sources.items():
        if sources.get(k) != v:
            raise ValueError(f"source digest mismatch for {k}")
    if sq._staging_sources() != plan.get("sources"):
        raise ValueError("staging sources mismatch against frozen plan")
    if report.get("primary") != plan.get("primary"):
        raise ValueError("report primary mismatch against frozen plan")
    sub_ref = ROOT / "benchmarks/results/substitute_quality.json"
    if _sha_file(sub_ref) != SUB_REF_SHA:
        raise ValueError("substitute_quality.json SHA mismatch")
    ref_data = json.loads(sub_ref.read_text())
    for field in ("model", "hardware", "versions", "physical_fraction", "model_files", "hot_start_sha256"):
        if report.get(field) != ref_data.get(field):
            raise ValueError(f"report {field} mismatch against substitute_quality anchor")
    corpora_plan = plan.get("corpora") or {}
    corpora_rep = report.get("corpora") or {}
    if tuple(corpora_rep.keys()) != sq.CORPORA or tuple(corpora_plan.keys()) != sq.CORPORA:
        raise ValueError("corpora order mismatch")
    required_score_keys = {"nll", "kl", "top1", "max_gate_tv", "cold_union"}
    tau = float(plan["layout"]["threshold"])
    for cname in sq.CORPORA:
        p_wins = corpora_plan[cname].get("windows") or []
        r_rows = corpora_rep[cname] or []
        if len(p_wins) != sq.WINDOWS or len(r_rows) != sq.WINDOWS:
            raise ValueError(f"window count mismatch for {cname}")
        p_hashes = [w["span_sha256"] for w in p_wins]
        r_hashes = [r["span_sha256"] for r in r_rows]
        if len(set(p_hashes)) != sq.WINDOWS or p_hashes != r_hashes:
            raise ValueError(f"unique spans mismatch for {cname}")
        for row in r_rows:
            if not _is_real_int(row.get("native_checks")) or row.get("native_checks") != la.L:
                raise ValueError(f"native_checks != {la.L}")
            scores = row.get("scores")
            if not isinstance(scores, dict) or set(scores.keys()) != set(la.MODES):
                raise ValueError(f"scores modes mismatch for {cname}")
            for mode in la.MODES:
                sc = scores.get(mode)
                if not isinstance(sc, dict):
                    raise ValueError(f"missing score dict for {cname}/{mode}")
                missing_keys = required_score_keys - set(sc.keys())
                if missing_keys:
                    raise ValueError(f"missing score keys for {cname}/{mode}: {sorted(missing_keys)}")
                for extra_key, extra_val in sc.items():
                    if extra_key in required_score_keys:
                        continue
                    if not _is_real_number(extra_val):
                        raise ValueError(f"invalid extra score metric {extra_key} for {cname}/{mode}")
                nll = sc.get("nll")
                if not _is_real_number(nll) or float(nll) < 0.0:
                    raise ValueError(f"invalid NLL for {cname}/{mode}")
                kl = sc.get("kl")
                top1 = sc.get("top1")
                tv = sc.get("max_gate_tv")
                cold_union = sc.get("cold_union")
                if not _is_real_number(kl):
                    raise ValueError(f"invalid KL for {cname}/{mode}")
                if not _is_real_number(tv):
                    raise ValueError(f"invalid max_gate_tv for {cname}/{mode}")
                if not _is_real_int(top1) or not (0 <= top1 <= la.T):
                    raise ValueError(f"invalid top1 for {cname}/{mode}")
                if not _is_real_int(cold_union) or cold_union < 0:
                    raise ValueError(f"invalid cold_union for {cname}/{mode}")
                kl_f, tv_f = float(kl), float(tv)
                if tv_f < 0.0 or tv_f > 1.0 + 1e-6:
                    raise ValueError(f"max_gate_tv out of bounds for {cname}/{mode}")
                if mode == "exact":
                    if top1 != la.T or abs(kl_f) > 1e-7 or abs(tv_f) > 1e-7:
                        raise ValueError("exact mode invariants violated")
                else:
                    if kl_f < -1e-6:
                        raise ValueError(f"negative KL exceeds tolerance for {cname}/{mode}")
                if tv_f > tau + 2e-6:
                    raise ValueError("gate TV bound exceeded")


def _validate_and_unpack_archive(archive_path: Path, report: Dict[str, Any], initial: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(archive_path, allow_pickle=False) as data:
        expected_keys = {"corpora", "modes", "spans", "demand", "predicted", "count", "margin"}
        if set(data.files) != expected_keys:
            raise ValueError(f"archive keys mismatch: {sorted(data.files)}")
        if tuple(data["corpora"].tolist()) != sq.CORPORA or tuple(data["modes"].tolist()) != tuple(la.MODES):
            raise ValueError("archive corpora/modes order mismatch")
        rep_spans = np.asarray([[r["span_sha256"] for r in report["corpora"][c]] for c in sq.CORPORA])
        if data["spans"].tolist() != rep_spans.tolist():
            raise ValueError("archive spans mismatch")
        if any(not HEX64_RE.match(str(s)) for s in data["spans"].ravel()):
            raise ValueError("invalid span digest in archive")
        n_c, n_m, n_w = len(sq.CORPORA), len(la.MODES), sq.WINDOWS
        blocks, length, e_bytes = la.hist.BLOCKS, la.L, la.E // 8
        demand_p, pred_p = data["demand"], data["predicted"]
        exp_d = (n_c, n_m, n_w, blocks, length, e_bytes)
        exp_p = (n_c, n_m, n_w, blocks, length - 1, e_bytes)
        if demand_p.shape != exp_d or demand_p.dtype != np.uint8 or pred_p.shape != exp_p or pred_p.dtype != np.uint8:
            raise ValueError("packed archive shape/dtype mismatch")
        demand = np.unpackbits(demand_p, axis=-1).view(bool)
        predicted = np.unpackbits(pred_p, axis=-1).view(bool)
        count, margin = data["count"], data["margin"]
        n_pred = int(predicted.sum())
        if count.shape != (n_pred,) or margin.shape != (n_pred,) or count.dtype != np.uint8 or margin.dtype != np.int8:
            raise ValueError("sparse count/margin shape or dtype mismatch")
        if np.any(count < 1) or np.any(count > 8) or np.any(margin == -128):
            raise ValueError("count range or margin sentinel violation")
        votes = np.zeros(predicted.shape, dtype=np.uint8)
        votes[predicted] = count
        gaps = np.full(predicted.shape, -128, dtype=np.int8)
        gaps[predicted] = margin
        if np.any(gaps[:, 0][predicted[:, 0]] < 0):
            raise ValueError("negative margin on exact step-0 prediction")
        if np.any(votes.sum(axis=-1) != la.W * la.K):
            raise ValueError("vote sum invariant violated")
        d_sum = demand.sum(axis=-1)
        if np.any(d_sum < la.K) or np.any(d_sum > la.W * la.K):
            raise ValueError("base layer union feasibility violated")
        for ci, cname in enumerate(sq.CORPORA):
            for mi, mode in enumerate(la.MODES):
                for wi, row in enumerate(report["corpora"][cname]):
                    cold_u = int((demand[ci, mi, wi] & ~initial).sum())
                    if cold_u != row["scores"][mode]["cold_union"]:
                        raise ValueError(f"cold_union mismatch at {cname}/{mode}/w{wi}")
        return demand, votes, gaps, data["spans"]


def load(report_path: Path, archive_path: Path, plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    r_path, a_path = Path(report_path), Path(archive_path)
    report = json.loads(r_path.read_text())
    p = sq.read_plan(sq.PLAN) if plan is None else plan
    _validate_report(report, a_path, p)
    initial = np.asarray(sub.q.masks_and_penalties()[0], dtype=bool)
    demand, votes, gaps, spans = _validate_and_unpack_archive(a_path, report, initial)
    return {"report": report, "plan": p, "initial": initial, "demand": demand, "votes": votes, "gaps": gaps, "spans": spans}


def _bootstrap_ci(deltas: np.ndarray, seed: int = BOOTSTRAP_SEED, reps: int = BOOTSTRAP_REPS) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    idx = rng.integers(0, n, size=(reps, n))
    totals = deltas[idx].sum(axis=1)
    lo, hi = np.percentile(totals, [2.5, 97.5])
    return float(lo), float(hi)


def _compare_rows(rows: List[Dict[str, Any]], slots: int, primary: bool) -> List[Dict[str, Any]]:
    by_key = {(r["ranker"], r["cutoff_rule"]): r for r in rows if r["slots"] == slots}
    sel = by_key[("selective", "a_audit")]
    out = []
    for ranker in ("context", "additive"):
        cur = by_key[(ranker, "a_audit")]
        d_cov = np.array([c["covered"] - s["covered"] for c, s in zip(cur["per_span"], sel["per_span"])], dtype=np.float64)
        d_wst = np.array([c["wasted"] - s["wasted"] for c, s in zip(cur["per_span"], sel["per_span"])], dtype=np.float64)
        d_net = 0.5 * d_cov - d_wst
        wins = int(np.sum(d_cov > 0))
        losses = int(np.sum(d_cov < 0))
        ties = int(len(d_cov) - wins - losses)
        if len(d_cov) != 12:
            raise ValueError(f"expected 12 pairs, got {len(d_cov)}")
        out.append({
            "contrast": f"{ranker}_minus_selective",
            "slots": slots,
            "cutoff_rule": "a_audit",
            "primary": primary and ranker == "additive",
            "sum_delta_covered": int(d_cov.sum()),
            "sum_delta_wasted": int(d_wst.sum()),
            "delta_covered_ci95": list(_bootstrap_ci(d_cov)),
            "delta_wasted_ci95": list(_bootstrap_ci(d_wst)),
            "secondary_net_0_5h_minus_w": float(d_net.sum()),
            "net_ci95": list(_bootstrap_ci(d_net)),
            "wins": wins, "losses": losses, "ties": ties,
        })
    return out


def check_totals(rows: List[Dict[str, Any]]) -> None:
    if len(rows) != 36:
        raise ValueError(f"expected 36 rows, got {len(rows)}")
    keys = {(r["slots"], r["ranker"], r["cutoff_rule"]) for r in rows}
    if len(keys) != 36:
        raise ValueError("expected 36 unique (slots, ranker, cutoff_rule) rows")
    for r in rows:
        if r.get("rate_pct") != 5:
            raise ValueError(f"expected rate_pct == 5, got {r.get('rate_pct')}")
        per_span = r.get("per_span") or []
        if len(per_span) != 12:
            raise ValueError(f"expected 12 per_span rows, got {len(per_span)}")
        for sp in per_span:
            demand = sp.get("demand")
            covered = sp.get("covered")
            wasted = sp.get("wasted")
            withheld = sp.get("withheld")
            if not isinstance(demand, int) or isinstance(demand, bool) or demand < 0:
                raise ValueError("invalid demand in per_span")
            if not isinstance(covered, int) or isinstance(covered, bool) or not (0 <= covered <= demand):
                raise ValueError("invalid covered in per_span")
            if not isinstance(wasted, int) or isinstance(wasted, bool) or not (0 <= wasted <= demand * 5 // 100):
                raise ValueError("invalid wasted in per_span")
            if not isinstance(withheld, int) or isinstance(withheld, bool) or withheld < 0:
                raise ValueError("invalid withheld in per_span")
        expected_totals = rs._totals(per_span)
        actual_totals = r.get("totals")
        if actual_totals != expected_totals:
            raise ValueError("arithmetic totals mismatch against rs._totals(per_span)")


def _verify_development(dev: Dict[str, Any], policies: Dict[str, List[Dict[str, Any]]]) -> None:
    dev_pol = dev.get("policies") or {}
    expected_digests = {
        p.name: _sha_file(p)
        for p in [
            la.REPORT,
            la.ARCHIVE,
            rs.SUMMARY,
            rs.AUDIT,
            Path(rs.__file__),
            Path(rs.ft.__file__),
            Path(rs.model.__file__),
            Path(rs.replay.__file__),
        ]
    }
    if dev.get("digests") != expected_digests:
        raise ValueError("dev digests mismatch")
    for tag, rows in policies.items():
        mode = tag.split(":")[1]
        orig_list = dev_pol.get(mode, [])
        if len(orig_list) != 36:
            raise ValueError(f"expected 36 dev policy rows for {mode}, got {len(orig_list)}")
        orig = {(r["slots"], r["ranker"], r["cutoff_rule"]): r for r in orig_list}
        for r in rows:
            key = (r["slots"], r["ranker"], r["cutoff_rule"])
            if key not in orig:
                raise ValueError(f"missing dev match for {mode} {key}")
            o = orig[key]
            if (r["fit_sha256"], r["cutoff"], r["calibration"], r["rate_pct"]) != (
                o["fit_sha256"], o["cutoff"], o["calibration"], o["rate_pct"]
            ):
                raise ValueError(f"dev replay mismatch for {mode} {key}")


def summarize(report_path: Path, archive_path: Path) -> Dict[str, Any]:
    loaded = load(report_path, archive_path)
    initial, demand, votes, gaps = loaded["initial"], loaded["demand"], loaded["votes"], loaded["gaps"]
    dev = json.loads(DEV_PATH.read_text())
    w_init, w_d, w_v, w_g = rs.training_wiki()
    if not np.array_equal(initial, w_init):
        raise ValueError("initial mask mismatch against training_wiki")
    policies: Dict[str, List[Dict[str, Any]]] = {}
    contrasts: Dict[str, Any] = {}
    for ci, cname in enumerate(sq.CORPORA):
        for mi, mode in enumerate(la.MODES):
            key = f"{cname}:{mode}"
            d_cat = np.concatenate([w_d[mi, :4], demand[ci, mi]], axis=0)
            v_cat = np.concatenate([w_v[mi, :4], votes[ci, mi]], axis=0)
            g_cat = np.concatenate([w_g[mi, :4], gaps[ci, mi]], axis=0)
            rows = rs.study(initial, d_cat, v_cat, g_cat, mode=mode, verify=False)
            check_totals(rows)
            policies[key] = rows
            contrasts[key] = {
                "primary_slots3": _compare_rows(rows, 3, primary=True),
                "exploratory_slots1": _compare_rows(rows, 1, primary=False),
            }
    _verify_development(dev, policies)
    return {
        "schema": "staging-summary-v1",
        "scope": "CPU simulation only; no live staging, transfer, or latency measurement",
        "provenance_sha256": {
            "report": _sha_file(Path(report_path)),
            "archive": _sha_file(Path(archive_path)),
            "plan": _sha_file(Path(sq.PLAN)),
            "development": _sha_file(DEV_PATH),
            "substitute_anchor": SUB_REF_SHA,
            "script": _sha_file(Path(__file__)),
        },
        "contrasts": contrasts,
        "policies": policies,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=sq.OUTPUT)
    parser.add_argument("--archive", type=Path, default=sq.ARCHIVE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = summarize(args.report, args.archive)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
