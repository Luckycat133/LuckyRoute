"""CPU-only deterministic study of utility-selected static layer staging on replay captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import _cut_graph, staging_utility as su
from luckyroute._safety import atomic_write_text
from scripts import replay_lookahead as replay, replay_staging as rs

SLOTS = 3
RATE_PCT = rs.RATE_PCT
DEV_PATH = ROOT / "benchmarks" / "results" / "staging_development.json"


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


BENEFITS = (25, 50)
COSTS = (0, 1, 2, 5, 10, 20)
GLOBAL_RULES = {50: "c_max_net_f050", 25: "d_max_net_f025"}


def _j100(hits, waste, projections, benefit, cost):
    return int(benefit) * int(hits) - 100 * int(waste) - int(cost) * int(projections)


def _span_totals(span_dicts):
    return {
        "hits": int(sum(int(d["hits"]) for d in span_dicts)),
        "waste": int(sum(int(d["waste"]) for d in span_dicts)),
        "demand": int(sum(int(d["demand"]) for d in span_dicts)),
        "projections": int(sum(int(d["projections"]) for d in span_dicts)),
    }


def _global_eval_totals(row):
    per_span = row["per_span"]
    if not isinstance(per_span, list) or len(per_span) != 12:
        raise ValueError(f"Expected 12 eval per_span entries, got {len(per_span) if isinstance(per_span, list) else type(per_span)}")
    return {
        "cutoff": float(row["cutoff"]),
        "covered": int(sum(int(d["covered"]) for d in per_span)),
        "wasted": int(sum(int(d["wasted"]) for d in per_span)),
        "demand": int(sum(int(d["demand"]) for d in per_span)),
    }


def compare(base, values, success, cutoff, rows):
    base = np.asarray(base, dtype=np.int64)
    values = np.asarray(values)
    success = np.asarray(success, dtype=bool)
    thresholds = su.menu(cutoff)
    tables = su.measure(base, values, success, thresholds)
    train_tables = tuple(np.asarray(arr[:4], dtype=np.int64) for arr in tables)
    test_tables = tuple(np.asarray(arr[4:], dtype=np.int64) for arr in tables)
    row_map = {r["cutoff_rule"]: r for r in rows}
    globals_out = {}
    for rule in ("a_audit", GLOBAL_RULES[50], GLOBAL_RULES[25]):
        row = row_map[rule]
        g_eval = _global_eval_totals(row)
        replay_choices = (1,) * 39
        replay_spans = su.measure(
            base[4:], values[4:], success[4:], (np.inf, float(row["cutoff"])), replay_choices
        )
        g_totals = _span_totals(replay_spans)
        if (
            g_totals["hits"] != g_eval["covered"]
            or g_totals["waste"] != g_eval["wasted"]
            or g_totals["demand"] != g_eval["demand"]
        ):
            raise ValueError(f"Global replay mismatch for {rule}: {g_totals} vs {g_eval}")
        stored_per_span = row.get("per_span")
        if not isinstance(stored_per_span, list) or len(stored_per_span) != len(replay_spans):
            raise ValueError(f"Global per_span length mismatch for {rule}")
        for actual, stored in zip(replay_spans, stored_per_span):
            actual_tuple = (int(actual["hits"]), int(actual["waste"]), int(actual["demand"]))
            stored_tuple = (int(stored["covered"]), int(stored["wasted"]), int(stored["demand"]))
            if actual_tuple != stored_tuple:
                raise ValueError(f"Global per_span mismatch for {rule}: {actual_tuple} vs {stored_tuple}")
        g_entry = dict(g_eval)
        g_entry["projections"] = int(g_totals["projections"])
        g_entry["per_span"] = replay_spans
        globals_out[rule] = g_entry
    records = []
    for benefit in BENEFITS:
        g_totals = globals_out[GLOBAL_RULES[benefit]]
        for cost in COSTS:
            global_actual = _j100(
                g_totals["covered"], g_totals["wasted"], g_totals["projections"], benefit, cost
            )
            global_or_off = max(0, int(global_actual))
            choices = tuple(int(x) for x in su.choose(*train_tables, benefit=benefit, cost=cost))
            if choices != su.choose_nested(*train_tables, benefit=benefit, cost=cost):
                raise ValueError("Nested graph cut disagrees with span enumeration")
            train_bound = int(su.certified_value(*train_tables, choices, benefit=benefit, cost=cost))
            train_spans = su.measure(base[:4], values[:4], success[:4], thresholds, choices)
            train_tot = _span_totals(train_spans)
            train_actual = _j100(
                train_tot["hits"], train_tot["waste"], train_tot["projections"], benefit, cost
            )
            if train_bound < 0 or train_bound > train_actual:
                raise ValueError(f"Train bound invariant violated: {train_bound} vs {train_actual}")
            test_bound = int(su.certified_value(*test_tables, choices, benefit=benefit, cost=cost))
            test_spans = su.measure(base[4:], values[4:], success[4:], thresholds, choices)
            test_tot = _span_totals(test_spans)
            test_actual = _j100(
                test_tot["hits"], test_tot["waste"], test_tot["projections"], benefit, cost
            )
            if test_bound > test_actual:
                raise ValueError(f"Test bound invariant violated: {test_bound} vs {test_actual}")
            selected_thresholds = [
                None if int(ch) == 0 else float(thresholds[int(ch)]) for ch in choices
            ]
            per_span_out = [
                {
                    "hits": int(d["hits"]),
                    "waste": int(d["waste"]),
                    "demand": int(d["demand"]),
                    "projections": int(d["projections"]),
                }
                for d in test_spans
            ]
            records.append({
                "benefit": int(benefit),
                "cost": int(cost),
                "choices": [int(ch) for ch in choices],
                "thresholds": selected_thresholds,
                "train_bound": int(train_bound),
                "train_actual": int(train_actual),
                "test_bound": int(test_bound),
                "test_actual": int(test_actual),
                "global_actual": int(global_actual),
                "global_or_off": int(global_or_off),
                "totals": test_tot,
                "per_span": per_span_out,
            })
    return {"globals": globals_out, "records": records}


def study(
    initial: np.ndarray,
    d_mode: np.ndarray,
    v_mode: np.ndarray,
    g_mode: np.ndarray,
    mode: str,
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    dev_map: Dict[tuple, Dict[str, Any]] = {}
    for entry in rows:
        key = (entry["slots"], entry["ranker"], entry["cutoff_rule"])
        if key in dev_map:
            raise ValueError(f"Duplicate dev entry key: {key}")
        dev_map[key] = entry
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
    vals, hits, _ = rankers_out["additive"]
    v_b, h_b = vals[..., :SLOTS], hits[..., :SLOTS]
    audit_cut = replay.threshold(
        v_b[:fit_spans], h_b[:fit_spans], int(base[:fit_spans].sum()), RATE_PCT
    )
    dev_entry = dev_map[(SLOTS, "additive", "a_audit")]
    if dev_entry["cutoff"] != audit_cut:
        raise ValueError(f"cutoff mismatch {mode} additive slots={SLOTS}")
    if dev_entry.get("router") != mode:
        raise ValueError(f"router mismatch {mode}: {dev_entry.get('router')!r}")
    if dev_entry.get("rate_pct") != 5:
        raise ValueError(f"rate_pct mismatch {mode}: {dev_entry.get('rate_pct')!r}")
    dev_per_span = dev_entry.get("per_span")
    if not isinstance(dev_per_span, list) or len(dev_per_span) != len(eval_idx):
        raise ValueError(f"per_span length mismatch {mode}")
    fit_digest = digests["additive"]
    if fit_digest != dev_entry.get("fit_sha256"):
        raise ValueError(f"fit_sha256 mismatch {mode}")
    return {
        "cutoff": audit_cut,
        "fit_sha256": fit_digest,
        **compare(
            base,
            v_b,
            h_b,
            audit_cut,
            [r for r in rows if r["ranker"] == "additive" and r["slots"] == SLOTS],
        ),
    }


def evaluate(dev_path: Path = DEV_PATH) -> Dict[str, Any]:
    initial, demand, votes, gaps = rs.training_wiki()
    dev_doc = json.loads(dev_path.read_text(encoding="utf-8"))
    policies = {
        mode: study(
            initial,
            demand[i],
            votes[i],
            gaps[i],
            mode=mode,
            rows=dev_doc["policies"][mode],
        )
        for i, mode in enumerate(rs.exp.MODES)
    }
    sources = {
        "script": Path(__file__),
        "staging_utility": Path(su.__file__),
        "cut_graph": Path(_cut_graph.__file__),
        "replay_staging": Path(rs.__file__),
        "replay_lookahead": Path(replay.__file__),
        "development": dev_path,
    }
    return {
        "schema": "staging-utility-study-v1",
        "scope": (
            "CPU replay of previously captured gate predictions; counts of projections; "
            "no live transfers; no speed."
        ),
        "provenance": {"calibration_spans": rs.exp.FIT, "total_spans": int(demand.shape[1])},
        "digests": {name: _sha_file(path) for name, path in sources.items()},
        "policies": policies,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static layer staging replay study.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        atomic_write_text(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
