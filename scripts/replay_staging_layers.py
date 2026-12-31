"""CPU-only deterministic study of static layer staging on replay captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import staging_layers as sl
from luckyroute._safety import atomic_write_text
from scripts import audit_staging as audit, replay_lookahead as replay, replay_staging as rs

SLOTS = 3
RATE_PCT = rs.RATE_PCT
DEV_PATH = ROOT / "benchmarks" / "results" / "staging_development.json"


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _masks_for_k(k: int, n_layers: int = 39) -> Dict[str, List[int]]:
    even = sorted({1 + int(math.floor((j + 0.5) * n_layers / k)) for j in range(k)})
    return {
        "first": list(range(1, k + 1)),
        "last": list(range(n_layers - k + 1, n_layers + 1)),
        "evenly_spaced": even,
    }


def _strip_by_layer(summary: Dict[str, Any]) -> Dict[str, int]:
    return {k: int(v) for k, v in summary.items() if k != "by_layer"}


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
        raise ValueError(f"fit_sha256 mismatch {mode} additive slots={SLOTS}")
    cal_hits = np.zeros(39, dtype=np.int64)
    span_events: List[tuple[sl.Event, ...]] = []
    for i in range(d_mode.shape[0]):
        demand, sizes, succ = audit._align_events(base[i], v_b[i], h_b[i], audit_cut)
        sim_row = replay.simulate(base[i], v_b[i], h_b[i], RATE_PCT, audit_cut)
        if i >= fit_spans:
            dev_row = dev_per_span[i - fit_spans]
            for k_cmp in ("demand", "covered", "wasted", "withheld"):
                if sim_row[k_cmp] != dev_row[k_cmp]:
                    raise ValueError(f"span mismatch {mode} span={i} key={k_cmp}")
        evs = tuple(
            sl.Event(int(demand[j]), j % 40, tuple(bool(y) for y in succ[j, : int(sizes[j])]))
            for j in range(demand.shape[0])
        )
        span_events.append(evs)
        full_cal = sl.compare(evs, 39, range(1, 40))
        if (
            full_cal["demand"] != sim_row["demand"]
            or full_cal["full_hits"] != sim_row["covered"]
            or full_cal["full_waste"] != sim_row["wasted"]
        ):
            raise ValueError(f"full_cal mismatch {mode} span={i}")
        if i < fit_spans:
            cal_hits += np.asarray(full_cal["by_layer"], dtype=np.int64)
    cal_list = [int(x) for x in cal_hits]
    if sum(cal_list) != dev_entry["calibration"]["covered"]:
        raise ValueError(f"calibration covered mismatch {mode}")
    cert_95 = list(sl.choose(tuple(cal_list), 95))
    k_primary = len(cert_95)
    sens = {str(p): list(sl.choose(tuple(cal_list), p)) for p in (80, 90, 99, 100)}
    masks = {"certified_95": cert_95}
    masks.update({f"certified_{p}": mask for p, mask in sens.items()})
    for rule, layers in _masks_for_k(k_primary, 39).items():
        masks[f"{rule}_k{k_primary}"] = layers
    records: List[Dict[str, Any]] = []
    for rule, active in masks.items():
        per_span: List[Dict[str, int]] = []
        totals: Dict[str, int] = {}
        for i in eval_idx:
            cmp_res = sl.compare(span_events[i], 39, active)
            floor_hits = sum(int(cmp_res["by_layer"][l - 1]) for l in active)
            if floor_hits != cmp_res["retained_floor"]:
                raise AssertionError(f"retained_floor mismatch {mode} {rule} span={i}")
            if not (
                floor_hits <= cmp_res["hits"]
                and cmp_res["waste"] <= cmp_res["full_waste"]
            ):
                raise AssertionError(f"certificate invariant failed {mode} {rule} span={i}")
            trimmed = _strip_by_layer(cmp_res)
            per_span.append(trimmed)
            for k_key, val in trimmed.items():
                totals[k_key] = totals.get(k_key, 0) + int(val)
        records.append({"rule": rule, "active_layers": active, "totals": totals, "per_span": per_span})
    return {
        "calibration_hits": cal_list,
        "fit_sha256": fit_digest,
        "cutoff": audit_cut,
        "certificate_95": cert_95,
        "sensitivity_layers": sens,
        "records": records,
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
        "staging_layers": Path(sl.__file__),
        "audit_staging": Path(audit.__file__),
        "replay_staging": Path(rs.__file__),
        "replay_lookahead": Path(replay.__file__),
        "development": dev_path,
    }
    return {
        "schema": "staging-layer-study-v1",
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
