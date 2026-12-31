#!/usr/bin/env python3
"""Public CPU-only staging sweep reproducing baseline, context, and additive routers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import forecast_table as ft, staging_score as model
from luckyroute._safety import atomic_write_text
from scripts import replay_lookahead as replay

exp = replay.exp
SUMMARY = ROOT / "benchmarks/results/lookahead_summary.json"
AUDIT = ROOT / "benchmarks/results/lookahead_audit.json"
RATE_PCT = 5
SLOTS = (1, 3)
GRID = [round(i / 100.0, 2) for i in range(101)]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _metrics(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    if probs.size == 0:
        return 0.0, 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _totals(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    return {k: int(sum(r[k] for r in rows)) for k in ("demand", "covered", "wasted", "withheld")}


def _fit_rankers(d_mode, initial, v_mode, g_mode, before, recent, previous, fit_spans):
    free = ~before[:, :, 1:]
    available = (v_mode > 0) & free
    cold = d_mode[:, :, 1:] & free

    bins = np.searchsorted(replay.BINS, g_mode, side="right") * 3
    cells_base = (bins + np.clip(v_mode.astype(np.int32) - 1, 0, 2)).astype(np.uint8)
    tbl_base = replay.fit(cells_base[:fit_spans], available[:fit_spans], cold[:fit_spans])
    s_base = tbl_base[np.arange(tbl_base.shape[0])[:, None], cells_base]

    cells_ctx = ft.features(v_mode, g_mode, initial[1:], recent, previous)
    tbl_ctx = ft.fit(cells_ctx[:fit_spans], available[:fit_spans], cold[:fit_spans])
    s_ctx = tbl_ctx[np.arange(tbl_ctx.shape[0])[:, None], cells_ctx]

    x = model.features(v_mode, g_mode, initial[1:], recent, previous, available)
    fit_avail = available[:fit_spans]
    n_fit = int(fit_avail.sum())
    y_fit = cold[:fit_spans][fit_avail].astype(np.uint8)
    fitted = np.asarray(model.fit(x[:n_fit], y_fit), dtype="<f4")
    s_add = np.zeros(available.shape, dtype=np.float32)
    s_add[available] = np.asarray(model.predict(x, fitted), dtype=np.float32)

    digests = {
        "selective": _sha_bytes(np.asarray(tbl_base, dtype="<f8").tobytes()),
        "context": _sha_bytes(np.asarray(tbl_ctx, dtype="<f4").tobytes()),
        "additive": _sha_bytes(fitted.tobytes()),
    }
    scores = {
        "selective": (*replay.top(s_base, available, cold), s_base),
        "context": (*replay.top(s_ctx, available, cold), s_ctx),
        "additive": (*replay.top(s_add, available, cold), s_add),
    }
    return scores, available, cold, digests


def _select_cutoff(candidates, pre_cal, cal_idx, objective, f_weight=0.0):
    best_cut, best_key, best_tot = candidates[0], None, {}
    for cut in candidates:
        tot = _totals([pre_cal[cut][i] for i in cal_idx])
        hits, waste = tot["covered"], tot["wasted"]
        val = float(hits) if objective == "max_coverage" else f_weight * float(hits) - float(waste)
        key = (-val, float(waste), float(-hits), -float(cut))
        if best_key is None or key < best_key:
            best_key, best_cut, best_tot = key, cut, tot
    return best_cut, best_tot


def _verify_audit(mode, ranker, slots, cutoff, eval_spans, summary_path=SUMMARY, audit_path=AUDIT):
    summary = json.loads(Path(summary_path).read_text())
    audit = json.loads(Path(audit_path).read_text())
    got = [[r["covered"], r["wasted"]] for r in eval_spans]
    if ranker == "selective":
        comps = summary.get("policies", {}).get(mode, {}).get("comparisons", [])
        matches = [
            x for x in comps
            if x.get("policy") == "selective" and x.get("slots") == slots and x.get("rate_pct") == RATE_PCT
        ]
        if len(matches) != 1 or cutoff != matches[0]["strict_cutoff"] or got != [r[1:3] for r in matches[0]["spans"]]:
            raise AssertionError(f"selective audit mismatch for {mode} slots={slots}")
    if ranker == "context":
        policies = audit.get("policies", {}).get(mode, [])
        matches = [
            x for x in policies
            if x.get("policy") == "filtered" and x.get("rate_pct") == RATE_PCT and x.get("slots") == slots
        ]
        if len(matches) != 1 or cutoff != matches[0]["strict_cutoff"] or got != matches[0]["by_span"]:
            raise AssertionError(f"context audit mismatch for {mode} slots={slots}")


def training_wiki(report_path=exp.REPORT, archive_path=exp.ARCHIVE, summary_path=SUMMARY):
    raw = json.loads(Path(report_path).read_text())
    results = json.loads(Path(summary_path).read_text())
    paths = (
        Path(report_path),
        Path(archive_path),
        Path(replay.__file__),
        Path(replay.pf.__file__),
        Path(replay.hist.block_cache.__file__),
    )
    digest = replay.quality.digest
    if {p.name: digest(p.read_bytes()) for p in paths} != results["sha256"]:
        raise ValueError("stale replay summary")
    return replay.load(raw, Path(archive_path))


def study(
    initial,
    demand,
    votes,
    gaps,
    *,
    mode,
    verify=False,
    summary_path=SUMMARY,
    audit_path=AUDIT,
) -> List[Dict[str, Any]]:
    if mode not in exp.MODES:
        raise ValueError(f"unknown mode: {mode}")
    init_arr = np.asarray(initial)
    d_mode = np.asarray(demand)
    v_mode = np.asarray(votes)
    g_mode = np.asarray(gaps)
    if init_arr.shape != (40, 384) or init_arr.dtype != bool:
        raise ValueError(f"expected initial shape (40, 384) bool, got shape {init_arr.shape} dtype {init_arr.dtype}")
    if d_mode.ndim != 4 or d_mode.shape[2:] != (40, 384) or d_mode.dtype != bool:
        raise ValueError(f"expected demand 4D shape [..., 40, 384] bool, got shape {d_mode.shape} dtype {d_mode.dtype}")
    expected_edge = d_mode.shape[:2] + (39, 384)
    if v_mode.shape != expected_edge or v_mode.dtype != np.uint8:
        raise ValueError(f"expected votes shape {expected_edge} uint8, got shape {v_mode.shape} dtype {v_mode.dtype}")
    if g_mode.shape != expected_edge or g_mode.dtype != np.int8:
        raise ValueError(f"expected gaps shape {expected_edge} int8, got shape {g_mode.shape} dtype {g_mode.dtype}")
    fit_spans = exp.FIT
    if d_mode.shape[0] <= fit_spans:
        raise ValueError("need spans beyond initial fit window")
    cal_idx = list(range(fit_spans))
    eval_idx = list(range(fit_spans, d_mode.shape[0]))

    before = np.stack([replay.pf.lfu_residents(x, init_arr) for x in d_mode])
    base = (d_mode & ~before).sum(axis=-1)
    recent = np.stack([replay.pf.history_scores(span)[0] > 0 for span in d_mode])
    previous = np.zeros_like(v_mode, dtype=bool)
    previous[:, 1:] = v_mode[:, :-1] > 0

    rankers, available, cold, digests = _fit_rankers(
        d_mode, init_arr, v_mode, g_mode, before, recent, previous, fit_spans
    )
    cal_mask = available[cal_idx]
    eval_mask = available[eval_idx]
    entries: List[Dict[str, Any]] = []

    for slots in SLOTS:
        for ranker, (vals, hits, full_scores) in rankers.items():
            v_b, h_b = vals[..., :slots], hits[..., :slots]
            cal_brier, cal_logloss = _metrics(full_scores[cal_idx][cal_mask], cold[cal_idx][cal_mask])
            eval_brier, eval_logloss = _metrics(full_scores[eval_idx][eval_mask], cold[eval_idx][eval_mask])
            audit_cut = replay.threshold(v_b[:fit_spans], h_b[:fit_spans], int(base[:fit_spans].sum()), RATE_PCT)

            cands = list(GRID)
            if audit_cut is not None and not any(math.isclose(c, audit_cut, abs_tol=1e-12) for c in cands):
                cands.append(float(audit_cut))
            pre_cal = {c: [replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, c) for i in cal_idx] for c in cands}
            b_cut, b_cal = _select_cutoff(cands, pre_cal, cal_idx, "max_coverage")
            c_cut, c_cal = _select_cutoff(cands, pre_cal, cal_idx, "max_net", 0.50)
            d_cut, d_cal = _select_cutoff(cands, pre_cal, cal_idx, "max_net", 0.25)
            cal_audit = _totals([replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, audit_cut) for i in cal_idx])

            selected = [
                ("a_audit", audit_cut, cal_audit),
                ("b_max_coverage", b_cut, b_cal),
                ("c_max_net_f050", c_cut, c_cal),
                ("d_max_net_f025", d_cut, d_cal),
            ]
            for label, fcut in (("fixed_0_8", 0.8), ("fixed_2_3", 2.0 / 3.0)):
                fixed_tot = _totals([replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, fcut) for i in cal_idx])
                selected.append((label, fcut, fixed_tot))

            for label, cut, cal_tot in selected:
                per_span = [replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, cut) for i in eval_idx]
                if verify and label == "a_audit":
                    _verify_audit(
                        mode, ranker, slots, cut, per_span, summary_path=summary_path, audit_path=audit_path
                    )
                entries.append({
                    "router": mode, "slots": slots, "ranker": ranker, "cutoff_rule": label, "cutoff": cut,
                    "rate_pct": RATE_PCT, "fit_sha256": digests[ranker],
                    "calibration_metrics": {"brier": cal_brier, "logloss": cal_logloss},
                    "brier": eval_brier, "logloss": eval_logloss,
                    "calibration": cal_tot,
                    "totals": _totals(per_span),
                    "per_span": per_span,
                })
    return entries


def evaluate(report_path=exp.REPORT, archive_path=exp.ARCHIVE, summary_path=SUMMARY, audit_path=AUDIT) -> Dict[str, Any]:
    initial, demand, votes, gaps = training_wiki(report_path, archive_path, summary_path)
    policies = {
        mode: study(
            initial,
            demand[i],
            votes[i],
            gaps[i],
            mode=mode,
            verify=True,
            summary_path=summary_path,
            audit_path=audit_path,
        )
        for i, mode in enumerate(exp.MODES)
    }
    sources = [
        Path(report_path),
        Path(archive_path),
        Path(summary_path),
        Path(audit_path),
        Path(__file__),
        Path(ft.__file__),
        Path(model.__file__),
        Path(replay.__file__),
    ]
    return {
        "schema": "staging-sweep-v1",
        "scope": (
            "Exploratory CPU replay on previously inspected WikiText-2 captures. "
            "A match assumes on-time staging, no transfer or latency measurement."
        ),
        "calibration_spans": exp.FIT,
        "eval_span_range": [exp.FIT, demand.shape[1]],
        "digests": {p.name: _sha_bytes(p.read_bytes()) for p in sources},
        "policies": policies,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=exp.REPORT)
    parser.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = evaluate(args.report, args.archive, args.summary, args.audit)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
