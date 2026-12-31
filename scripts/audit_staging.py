#!/usr/bin/env python3
"""Independent CPU-only prefix-loss and hindsight-oracle audit for staging_development."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import staging_oracle
from luckyroute import staging_pacing as pace
from luckyroute._safety import atomic_write_text
from scripts import replay_lookahead as replay, replay_staging as rs

DEV_JSON = ROOT / "benchmarks/results/staging_development.json"
RANKERS = ("selective", "additive")
RATE_PCT = rs.RATE_PCT
TARGET_CANDIDATES = (0, 1, 2, 4, 8, 16)


def _sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Missing file for digest: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_digests() -> Dict[str, str]:
    paths = [
        ROOT / "scripts/audit_staging.py",
        ROOT / "scripts/replay_staging.py",
        ROOT / "scripts/replay_lookahead.py",
        ROOT / "luckyroute/staging_oracle.py",
        ROOT / "luckyroute/staging_pacing.py",
        ROOT / "luckyroute/_safety.py",
        ROOT / "luckyroute/staging_score.py",
        ROOT / "luckyroute/forecast_table.py",
        ROOT / "luckyroute/prefetch_budget.py",
        DEV_JSON,
    ]
    return {str(p.relative_to(ROOT)): _sha256_file(p) for p in paths}


def _align_events(
    base_span: np.ndarray,
    vals_span: np.ndarray,
    succ_span: np.ndarray,
    cutoff: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_blocks, n_layers, slots = vals_span.shape
    mask = np.isfinite(vals_span) if cutoff is None else (np.isfinite(vals_span) & (vals_span > cutoff))
    sizes_full = np.zeros((n_blocks, n_layers + 1), dtype=np.int64)
    sizes_full[:, 1:] = mask.sum(axis=2).astype(np.int64)
    succ_full = np.zeros((n_blocks, n_layers + 1, slots), dtype=np.bool_)
    succ_full[:, 1:, :] = (succ_span & mask).astype(np.bool_)
    return (
        base_span.reshape(-1).astype(np.int64),
        sizes_full.reshape(-1).astype(np.int64),
        succ_full.reshape(-1, slots).astype(np.bool_),
    )


def _skip_dispatch_oracle(base_flat: np.ndarray, succ_flat: np.ndarray, rate_pct: int = RATE_PCT) -> int:
    running_base = usable = 0
    for u, h_row in zip(base_flat.tolist(), succ_flat.sum(axis=1).tolist()):
        usable += min(int(h_row), int((running_base * rate_pct) // 100))
        running_base += int(u)
    return int(usable)


def _sum_totals(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    keys = set()
    for r in rows:
        keys.update(k for k, v in r.items() if isinstance(v, int) and not isinstance(v, bool))
    out: Dict[str, int] = {}
    for k in sorted(keys):
        if k in ("span_index", "span_pos", "target", "feedback_target"):
            continue
        out[k] = sum(int(r.get(k, 0)) for r in rows)
    return out


def _select_additive_target(
    base_fit: np.ndarray,
    v_fit: np.ndarray,
    h_fit: np.ndarray,
    audit_cut: float,
    slots: int,
) -> Tuple[int, Dict[str, int]]:
    candidates = [m * slots for m in TARGET_CANDIDATES]
    best_target = candidates[0]
    best_key: Optional[Tuple[int, int, int]] = None
    best_cal: Dict[str, int] = {"demand": 0, "covered": 0, "wasted": 0, "withheld": 0}
    for target in candidates:
        tot_d = tot_c = tot_w = tot_wh = 0
        for i in range(base_fit.shape[0]):
            res = pace.replay(base_fit[i], v_fit[i], h_fit[i], audit_cut, target)
            d, c, w, wh = res["demand"], res["covered"], res["wasted"], res["withheld"]
            tot_d += int(d)
            tot_c += int(c)
            tot_w += int(w)
            tot_wh += int(wh)
        key = (-tot_c, tot_w, target)
        if best_key is None or key < best_key:
            best_key = key
            best_target = target
            best_cal = {
                "demand": tot_d,
                "covered": tot_c,
                "wasted": tot_w,
                "withheld": tot_wh,
            }
    return best_target, best_cal


def audit_mode(
    initial: np.ndarray,
    d_mode: np.ndarray,
    v_mode: np.ndarray,
    g_mode: np.ndarray,
    mode: str,
    dev_entries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if len(dev_entries) != 36:
        raise ValueError(f"Expected 36 dev_entries for mode {mode}, got {len(dev_entries)}")
    dev_map: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    for e in dev_entries:
        if e.get("router") != mode:
            raise ValueError(f"Wrong router mode in dev entry: {e.get('router')} != {mode}")
        if e.get("rate_pct") != RATE_PCT:
            raise ValueError(f"Wrong rate_pct in dev entry: {e.get('rate_pct')} != {RATE_PCT}")
        key = (e["slots"], e["ranker"], e["cutoff_rule"])
        if key in dev_map:
            raise ValueError(f"Duplicate dev entry key: {key}")
        dev_map[key] = e
    fit_spans = rs.exp.FIT
    eval_idx = list(range(fit_spans, d_mode.shape[0]))
    before = np.stack([replay.pf.lfu_residents(x, initial) for x in d_mode])
    base = (d_mode & ~before).sum(axis=-1)
    recent = np.stack([replay.pf.history_scores(span)[0] > 0 for span in d_mode])
    previous = np.zeros_like(v_mode, dtype=bool)
    previous[:, 1:] = v_mode[:, :-1] > 0
    rankers_out, _, _, digests = rs._fit_rankers(
        d_mode, initial, v_mode, g_mode, before, recent, previous, fit_spans
    )
    results: List[Dict[str, Any]] = []
    for ranker in RANKERS:
        for slots in rs.SLOTS:
            vals, hits, _ = rankers_out[ranker]
            v_b, h_b = vals[..., :slots], hits[..., :slots]
            audit_cut = replay.threshold(
                v_b[:fit_spans], h_b[:fit_spans], int(base[:fit_spans].sum()), RATE_PCT
            )
            dev_entry = dev_map[(slots, ranker, "a_audit")]
            if dev_entry["cutoff"] != audit_cut:
                raise ValueError(f"cutoff mismatch {mode} {ranker} slots={slots}")
            fit_digest = digests[ranker]
            if fit_digest != dev_entry.get("fit_sha256"):
                raise ValueError(f"fit_sha256 mismatch {mode} {ranker} slots={slots}")
            cal_sim_rows = [
                replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, audit_cut)
                for i in range(fit_spans)
            ]
            cal_static_totals = _sum_totals(cal_sim_rows)
            dev_cal = dev_entry.get("calibration")
            if not isinstance(dev_cal, dict):
                raise ValueError(f"calibration missing for {mode} {ranker} slots={slots}")
            for k in ("demand", "covered", "wasted", "withheld"):
                if dev_cal[k] != cal_static_totals[k]:
                    raise ValueError(
                        f"calibration parity mismatch {mode} {ranker} slots={slots} {k}"
                    )

            per_span: List[Dict[str, Any]] = []
            feedback_rows: List[Dict[str, int]] = []
            selected_target: Optional[int] = None
            cal_feedback_totals: Optional[Dict[str, int]] = None
            if ranker == "additive":
                selected_target, cal_feedback_totals = _select_additive_target(
                    base[:fit_spans], v_b[:fit_spans], h_b[:fit_spans], audit_cut, slots
                )

            for span_pos, span_i in enumerate(eval_idx):
                sim_row = replay.simulate(base[span_i], v_b[span_i], h_b[span_i], RATE_PCT, audit_cut)
                dev_row = dev_entry["per_span"][span_pos]
                static_mismatch = int(
                    (sim_row["covered"], sim_row["wasted"])
                    != (dev_row["covered"], dev_row["wasted"])
                )
                b_base, b_sizes, b_succ = _align_events(base[span_i], v_b[span_i], h_b[span_i], None)
                c_base, c_sizes, c_succ = _align_events(base[span_i], v_b[span_i], h_b[span_i], audit_cut)
                o_uncut = staging_oracle.solve(b_base, b_sizes, b_succ, RATE_PCT)
                o_cut = staging_oracle.solve(c_base, c_sizes, c_succ, RATE_PCT)
                top_b = int(h_b[span_i].sum())
                skip_h = _skip_dispatch_oracle(b_base, b_succ, RATE_PCT)
                skip_w = 0

                sh, sw = int(sim_row["covered"]), int(sim_row["wasted"])
                ch, cw = int(o_cut.covered), int(o_cut.wasted)
                uh, uw = int(o_uncut.covered), int(o_uncut.wasted)

                ceilings = {
                    "top": top_b,
                    "skip": skip_h,
                    "uncut": uh,
                    "cut": ch,
                    "static": sh,
                }
                dp_ok = bool(
                    ceilings["top"] >= ceilings["skip"] >= ceilings["uncut"] >= ceilings["cut"] >= ceilings["static"]
                )
                slot_one_skip_eq_uncut = bool(slots != 1 or skip_h == uh)

                row: Dict[str, Any] = {
                    "span_index": int(span_i),
                    "span_pos": int(span_pos),
                    "demand": int(sim_row["demand"]),
                    "static_covered": sh,
                    "static_wasted": sw,
                    "static_withheld": int(sim_row["withheld"]),
                    "cut_covered": ch,
                    "cut_wasted": cw,
                    "uncut_covered": uh,
                    "uncut_wasted": uw,
                    "skip_covered": skip_h,
                    "skip_wasted": skip_w,
                    "top_covered": top_b,
                    "top_wasted": 0,
                    "static_mismatch": static_mismatch,
                    "dp_order_ok": int(dp_ok),
                    "slot_one_skip_eq_uncut": int(slot_one_skip_eq_uncut),
                    "domination_ok": int(uh >= ch >= sh),
                    "nested_ok": int(top_b >= uh >= ch),
                }
                if ranker == "additive" and selected_target is not None:
                    res = pace.replay(
                        base[span_i], v_b[span_i], h_b[span_i], audit_cut, selected_target
                    )
                    fd, fc, fw, fwh = res["demand"], res["covered"], res["wasted"], res["withheld"]
                    fb_row = {
                        "span_index": int(span_i),
                        "span_pos": int(span_pos),
                        "target": int(selected_target),
                        "demand": int(fd),
                        "covered": int(fc),
                        "wasted": int(fw),
                        "withheld": int(fwh),
                        "uncut_ge_feedback": int(uh >= int(fc)),
                    }
                    feedback_rows.append(fb_row)
                    row["feedback_target"] = int(selected_target)
                    row["feedback_demand"] = int(fd)
                    row["feedback_covered"] = int(fc)
                    row["feedback_wasted"] = int(fw)
                    row["feedback_withheld"] = int(fwh)
                    row["uncut_ge_feedback"] = int(uh >= int(fc))
                per_span.append(row)

            totals = _sum_totals(per_span)
            totals["uncut_ge_feedback_all_spans"] = int(
                all(r["uncut_ge_feedback"] == 1 for r in feedback_rows)
            ) if feedback_rows else 1
            dev_per_span = dev_entry.get("per_span")
            if not isinstance(dev_per_span, list) or len(dev_per_span) != len(per_span):
                raise ValueError(f"per_span length mismatch {mode} {ranker} slots={slots}")
            for i, (got_r, exp_r) in enumerate(zip(per_span, dev_per_span)):
                for k in ("demand", "covered", "wasted", "withheld"):
                    if got_r["demand" if k == "demand" else "static_" + k] != exp_r[k]:
                        raise ValueError(f"per_span mismatch {mode} {ranker} slots={slots} span={i} {k}")
            dev_totals = dev_entry["totals"]
            for k in ("demand", "covered", "wasted", "withheld"):
                if totals["demand" if k == "demand" else "static_" + k] != dev_totals[k]:
                    raise ValueError(f"totals mismatch {mode} {ranker} slots={slots} {k}")
            entry: Dict[str, Any] = {
                "router": mode,
                "slots": int(slots),
                "ranker": ranker,
                "cutoff_rule": "a_audit",
                "cutoff": float(audit_cut) if audit_cut is not None else None,
                "rate_pct": int(RATE_PCT),
                "fit_sha256": fit_digest,
                "calibration": cal_static_totals,
                "totals": totals,
                "per_span": per_span,
            }
            if ranker == "additive":
                entry["feedback"] = {
                    "selected_target": int(selected_target if selected_target is not None else 0),
                    "calibration_totals": cal_feedback_totals,
                    "eval_totals": _sum_totals(feedback_rows),
                    "per_span": feedback_rows,
                }
            results.append(entry)
    return results


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only audit for staging_development.")
    parser.add_argument("--out", type=Path, default=None, help="Output path; omit for stdout.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    dev_data = json.loads(DEV_JSON.read_text())
    initial, demand, votes, gaps = rs.training_wiki()

    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    all_entries: List[Dict[str, Any]] = []
    for mode_idx, mode in enumerate(rs.exp.MODES):
        dev_entries = dev_data["policies"][mode]
        mode_entries = audit_mode(
            initial, demand[mode_idx], votes[mode_idx], gaps[mode_idx], mode, dev_entries
        )
        by_mode[mode] = mode_entries
        all_entries.extend(mode_entries)

    static_mismatches = sum(r["static_mismatch"] for e in all_entries for r in e["per_span"])
    dom_violations = sum(1 - r["domination_ok"] for e in all_entries for r in e["per_span"])
    nest_violations = sum(1 - r["nested_ok"] for e in all_entries for r in e["per_span"])
    dp_violations = sum(1 - r["dp_order_ok"] for e in all_entries for r in e["per_span"])
    slot_one_violations = sum(1 - r["slot_one_skip_eq_uncut"] for e in all_entries for r in e["per_span"])
    feedback_violations = sum(
        1 - r["uncut_ge_feedback"]
        for e in all_entries
        for r in e.get("feedback", {}).get("per_span", [])
    )

    payload: Dict[str, Any] = {
        "schema": "audit-staging-v1",
        "dataset": "wikitext-2",
        "scope": "explicit CPU replay, hypothetical timely reads, no live transfers",
        "rate_pct": int(RATE_PCT),
        "n_entries": len(all_entries),
        "digests": _collect_digests(),
        "checks": {
            "exact_static_mismatches": int(static_mismatches),
            "domination_violations": int(dom_violations),
            "nested_violations": int(nest_violations),
            "dp_ceiling_violations": int(dp_violations),
            "slot_one_skip_eq_uncut_violations": int(slot_one_violations),
            "feedback_violations": int(feedback_violations),
        },
        "by_mode": by_mode,
    }
    bad_checks = {k: v for k, v in payload["checks"].items() if int(v) != 0}
    if bad_checks:
        raise ValueError(f"Nonzero audit checks: {bad_checks}")
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"

    if args.out is not None:
        atomic_write_text(args.out, rendered)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
