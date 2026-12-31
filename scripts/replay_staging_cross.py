"""Exploratory CPU replay of utility-selected layer staging across disjoint windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import replay_staging_utility as u, summarize_staging as ss

RESULTS_DIR = ROOT / "benchmarks" / "results"
SUMMARY_PATH = RESULTS_DIR / "staging_summary.json"
UTILITY_PATH = RESULTS_DIR / "staging_utility.json"
CROSS_KEYS = ("math:exact", "math:mass_guard", "code:exact", "code:mass_guard")


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen(fresh: Dict[str, Any], reference: Dict[str, Any]) -> None:
    for field in ("fit_sha256", "cutoff"):
        if field not in fresh or field not in reference or fresh[field] != reference[field]:
            raise ValueError(f"Frozen {field} mismatch: {fresh.get(field)} != {reference.get(field)}")
    expected_pairs = [(b, c) for b in u.BENEFITS for c in u.COSTS]
    ref_pairs = [(r.get("benefit"), r.get("cost")) for r in reference.get("records", [])]
    fresh_pairs = [(r.get("benefit"), r.get("cost")) for r in fresh.get("records", [])]
    if ref_pairs != expected_pairs or fresh_pairs != expected_pairs:
        raise ValueError("Frozen record (benefit, cost) pairs do not match exact 12-pair sequence")
    ref_recs = {(r["benefit"], r["cost"]): r for r in reference.get("records", [])}
    fresh_recs = {(r["benefit"], r["cost"]): r for r in fresh.get("records", [])}
    for pair in expected_pairs:
        fr, rr = fresh_recs[pair], ref_recs[pair]
        for k in ("choices", "thresholds", "train_bound", "train_actual"):
            if k not in fr or k not in rr:
                raise ValueError(f"Missing frozen field {k} on {pair}")
            if fr[k] != rr[k]:
                raise ValueError(f"Frozen mismatch on {pair} field {k}")
    ref_globals = reference.get("globals", {})
    fresh_globals = fresh.get("globals", {})
    for rule in ("a_audit", u.GLOBAL_RULES[50], u.GLOBAL_RULES[25]):
        if rule not in fresh_globals or rule not in ref_globals:
            raise ValueError(f"Missing global rule {rule}")
        fg, rg = fresh_globals[rule], ref_globals[rule]
        if "cutoff" not in fg or "cutoff" not in rg:
            raise ValueError(f"Missing global cutoff for {rule}")
        if fg["cutoff"] != rg["cutoff"]:
            raise ValueError(f"Global cutoff mismatch for {rule}")


def _verify_inputs(summary: Dict[str, Any], utility_doc: Dict[str, Any], report_p: Path, archive_p: Path) -> Dict[str, str]:
    expected_prov = {
        "report": _sha_file(report_p),
        "archive": _sha_file(archive_p),
        "plan": _sha_file(Path(ss.sq.PLAN)),
        "development": _sha_file(ss.DEV_PATH),
        "substitute_anchor": ss.SUB_REF_SHA,
        "script": _sha_file(Path(ss.__file__)),
    }
    if summary.get("provenance_sha256") != expected_prov:
        raise ValueError("Stale staging_summary.json: provenance_sha256 mismatch")
    u_eval = u.evaluate(ss.DEV_PATH)
    if u_eval != utility_doc:
        raise ValueError("Stale staging_utility.json: does not match u.evaluate(ss.DEV_PATH)")
    u_digests = u_eval.get("digests", {})
    prov_out = {k: v for k, v in expected_prov.items() if k != "script"}
    prov_out["summary_script"] = expected_prov["script"]
    return {**prov_out, **{f"utility:{k}": v for k, v in u_digests.items()}, "utility_doc": _sha_file(UTILITY_PATH), "summary_doc": _sha_file(SUMMARY_PATH)}


def evaluate(report: Path = ss.sq.OUTPUT, archive: Path = ss.sq.ARCHIVE) -> Dict[str, Any]:
    report_p, archive_p = Path(report), Path(archive)
    loaded = ss.load(report_p, archive_p)
    w_init, w_d, w_v, w_g = u.rs.training_wiki()
    if not np.array_equal(loaded["initial"], w_init):
        raise ValueError("initial mask mismatch against training_wiki")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    utility_doc = json.loads(UTILITY_PATH.read_text(encoding="utf-8"))
    dev_doc = json.loads(ss.DEV_PATH.read_text(encoding="utf-8"))
    summary_policies = summary.get("policies", {})
    if set(summary_policies.keys()) != set(CROSS_KEYS):
        raise ValueError(f"summary policies keys mismatch: {sorted(summary_policies.keys())} != {sorted(CROSS_KEYS)}")
    ss._verify_development(dev_doc, summary_policies)
    input_digests = _verify_inputs(summary, utility_doc, report_p, archive_p)
    fit_n = u.rs.exp.FIT
    policies: Dict[str, Any] = {}
    for ci, cname in enumerate(ss.sq.CORPORA):
        for mi, mode in enumerate(ss.la.MODES):
            key = f"{cname}:{mode}"
            if key not in CROSS_KEYS:
                raise ValueError(f"Unknown cross key: {key}")
            d_cat = np.concatenate([w_d[mi, :fit_n], loaded["demand"][ci, mi]], axis=0)
            v_cat = np.concatenate([w_v[mi, :fit_n], loaded["votes"][ci, mi]], axis=0)
            g_cat = np.concatenate([w_g[mi, :fit_n], loaded["gaps"][ci, mi]], axis=0)
            studied = u.study(loaded["initial"], d_cat, v_cat, g_cat, mode=mode, rows=summary_policies[key])
            verify_frozen(studied, utility_doc["policies"][mode])
            policies[key] = studied
    if set(policies.keys()) != set(CROSS_KEYS):
        raise ValueError(f"Final policies keys mismatch: {sorted(policies.keys())} != {sorted(CROSS_KEYS)}")
    script_sha = _sha_file(Path(__file__))
    return {
        "schema": "staging-utility-cross-v1",
        "scope": "CPU replay only; exploratory; no measured transfers or timing.",
        "digests": {**input_digests, "script": script_sha},
        "policies": policies,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-window CPU replay study.")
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
