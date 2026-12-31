"""CPU audit follow-on for staging prefetch transfer captures (simulation only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text  # noqa: E402
from scripts import audit_staging as audit  # noqa: E402
from scripts import replay_staging as rs  # noqa: E402
from scripts import replay_staging_layers as layers  # noqa: E402
from scripts import summarize_staging as ss  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
DEFAULT_SUMMARY = RESULTS_DIR / "staging_summary.json"
DEFAULT_AUDIT = RESULTS_DIR / "staging_audit.json"
DEFAULT_LAYERS = RESULTS_DIR / "staging_layers.json"
PINNED_LAYERS_SHA256 = "019c7d5f90ebab0e5cb45e9bde9e253f97e09e0c77fae8dba0fd36f2c109aa55"
PINNED_AUDIT_SHA256 = "aa1a6550ff486c72b072603df4a9880998ddcdf8e0956f0633caa25355c15be4"
EXPECTED_CHECK_KEYS = (
    "domination_violations",
    "dp_ceiling_violations",
    "exact_static_mismatches",
    "feedback_violations",
    "nested_violations",
    "slot_one_skip_eq_uncut_violations",
)
def _verify_checks(checks: Dict[str, Any]) -> None:
    if set(checks.keys()) != set(EXPECTED_CHECK_KEYS):
        raise ValueError(f"unexpected check keys: {sorted(checks.keys())}")
    if any(checks[k] != 0 for k in EXPECTED_CHECK_KEYS):
        raise ValueError(f"non-zero audit checks: {checks}")


def _entry_key(entry: Dict[str, Any]) -> Tuple[str, int]:
    return (entry["ranker"], entry["slots"])


def _index_by_key(
    mode: str,
    entries: List[Dict[str, Any]],
    label: str,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    want_keys = {(r, s) for r in ("selective", "additive") for s in (1, 3)}
    if len(entries) != 4:
        raise ValueError(f"expected 4 {label} entries for {mode}, got {len(entries)}")
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for entry in entries:
        if entry.get("router") != mode:
            raise ValueError(
                f"{label} router mismatch for {mode}: {entry.get('router')!r}"
            )
        key = _entry_key(entry)
        if key in by_key:
            raise ValueError(f"duplicate {label} entry key for {mode}: {key}")
        by_key[key] = entry
    if set(by_key.keys()) != want_keys:
        raise ValueError(
            f"unexpected {label} keys for {mode}: {sorted(by_key.keys())}"
        )
    return by_key


def _verify_span_rows(
    mode: str,
    ranker: str,
    slots: int,
    rows: List[Dict[str, Any]],
) -> None:
    if len(rows) != 12:
        raise ValueError(
            f"expected 12 per_span rows for {mode}/{ranker}/slots={slots}, "
            f"got {len(rows)}"
        )
    for row in rows:
        top = row["top_covered"]
        skip = row["skip_covered"]
        uncut = row["uncut_covered"]
        cut = row["cut_covered"]
        stat = row["static_covered"]
        if row["static_mismatch"] != 0 or not (
            top >= skip >= uncut >= cut >= stat
        ):
            raise ValueError(
                f"span coverage ordering failed for {mode}/{ranker}"
            )
        if slots == 1 and uncut != skip:
            raise ValueError(
                f"slots=1 uncut != skip for {mode}/{ranker}"
            )
        if ranker == "additive":
            if uncut < row["feedback_covered"]:
                raise ValueError(
                    f"additive uncut < feedback_covered for "
                    f"{mode}/slots={slots}"
                )
def _verify_entries(
    mode: str,
    entries: List[Dict[str, Any]],
    reference: List[Dict[str, Any]],
) -> None:
    entry_map = _index_by_key(mode, entries, "entry")
    ref_map = _index_by_key(mode, reference, "reference")
    for key, entry in entry_map.items():
        ranker, slots = key
        ref = ref_map[key]
        if (
            entry["calibration"] != ref["calibration"]
            or entry["cutoff"] != ref["cutoff"]
            or entry.get("cutoff_rule") != ref.get("cutoff_rule")
            or entry.get("rate_pct") != ref.get("rate_pct")
            or entry["fit_sha256"] != ref["fit_sha256"]
        ):
            raise ValueError(
                f"audit metadata mismatch for {mode}/{ranker}/slots={slots}"
            )
        fb = entry.get("feedback")
        ref_fb = ref.get("feedback")
        if ranker == "additive":
            if not isinstance(fb, dict) or not isinstance(ref_fb, dict):
                raise ValueError(
                    f"additive feedback missing for {mode}/slots={slots}"
                )
            if (
                fb["selected_target"] != ref_fb["selected_target"]
                or fb["calibration_totals"] != ref_fb["calibration_totals"]
            ):
                raise ValueError(
                    f"additive feedback mismatch for {mode}/slots={slots}"
                )
        _verify_span_rows(mode, ranker, slots, entry["per_span"])


def _verify_projection(
    mode: str,
    recovered: Dict[str, Any],
    reference: Dict[str, Any],
) -> None:
    for field in (
        "fit_sha256",
        "cutoff",
        "calibration_hits",
        "certificate_95",
        "sensitivity_layers",
    ):
        if recovered.get(field) != reference.get(field):
            raise ValueError(f"projection {field} mismatch for {mode}")
    rec_rules: Dict[str, Tuple[int, ...]] = {}
    for rec in recovered.get("records", []):
        rule = rec["rule"]
        if rule in rec_rules:
            raise ValueError(f"duplicate recovered rule {rule} for {mode}")
        rec_rules[rule] = tuple(rec["active_layers"])
    ref_rules: Dict[str, Tuple[int, ...]] = {}
    for rec in reference.get("records", []):
        rule = rec["rule"]
        if rule in ref_rules:
            raise ValueError(f"duplicate reference rule {rule} for {mode}")
        ref_rules[rule] = tuple(rec["active_layers"])
    if rec_rules != ref_rules:
        raise ValueError(f"projection active_layers mismatch for {mode}")


def evaluate(
    report: Path = ss.sq.OUTPUT,
    archive: Path = ss.sq.ARCHIVE,
    summary_path: Path = DEFAULT_SUMMARY,
    audit_path: Path = DEFAULT_AUDIT,
    layers_path: Path = DEFAULT_LAYERS,
) -> Dict[str, Any]:
    report_p = Path(report)
    archive_p = Path(archive)
    summary_p = Path(summary_path)
    audit_p = Path(audit_path)
    layers_p = Path(layers_path)
    loaded = ss.load(report_p, archive_p)
    initial = loaded["initial"]
    demand = loaded["demand"]
    votes = loaded["votes"]
    gaps = loaded["gaps"]
    w_init, w_d, w_v, w_g = rs.training_wiki()
    if not np.array_equal(initial, w_init):
        raise ValueError("initial mask mismatch against training_wiki")
    audit_digest = hashlib.sha256(audit_p.read_bytes()).hexdigest()
    if audit_digest != PINNED_AUDIT_SHA256:
        raise ValueError(f"audit sha256 mismatch: {audit_digest} != {PINNED_AUDIT_SHA256}")
    layers_digest = hashlib.sha256(layers_p.read_bytes()).hexdigest()
    if layers_digest != PINNED_LAYERS_SHA256:
        raise ValueError(f"layers sha256 mismatch: {layers_digest} != {PINNED_LAYERS_SHA256}")
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    staging_audit = json.loads(audit_p.read_text(encoding="utf-8"))
    staging_layers = json.loads(layers_p.read_text(encoding="utf-8"))
    expected_prov = {
        "report": ss._sha_file(report_p),
        "archive": ss._sha_file(archive_p),
        "plan": ss._sha_file(Path(ss.sq.PLAN)),
        "development": ss._sha_file(ss.DEV_PATH),
        "substitute_anchor": ss.SUB_REF_SHA,
        "script": ss._sha_file(Path(ss.__file__)),
    }
    if summary.get("provenance_sha256") != expected_prov:
        raise ValueError("summary provenance_sha256 mismatch")
    ss._verify_development(
        json.loads(ss.DEV_PATH.read_text(encoding="utf-8")),
        summary["policies"],
    )
    if staging_audit.get("digests") != audit._collect_digests():
        raise ValueError("staging_audit digests mismatch")
    _verify_checks(staging_audit["checks"])
    by_mode_ref = staging_audit["by_mode"]
    expected_policy_keys = {f"{c}:{m}" for c in ss.sq.CORPORA for m in ss.la.MODES}
    if set(summary.get("policies", {}).keys()) != expected_policy_keys:
        raise ValueError("summary policies keys mismatch")
    if set(by_mode_ref.keys()) != set(ss.la.MODES):
        raise ValueError("staging_audit by_mode keys mismatch")
    layers_by_mode_ref = staging_layers["policies"]
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    sparse_by_task: Dict[str, Dict[str, Any]] = {}
    for ci, cname in enumerate(ss.sq.CORPORA):
        for mi, mode in enumerate(ss.la.MODES):
            key = f"{cname}:{mode}"
            policies = summary["policies"][key]
            d_cat = np.concatenate([w_d[mi, : rs.exp.FIT], demand[ci, mi]], axis=0)
            v_cat = np.concatenate([w_v[mi, : rs.exp.FIT], votes[ci, mi]], axis=0)
            g_cat = np.concatenate([w_g[mi, : rs.exp.FIT], gaps[ci, mi]], axis=0)
            audited = audit.audit_mode(
                initial,
                d_cat,
                v_cat,
                g_cat,
                mode,
                policies,
            )
            _verify_entries(mode, audited, by_mode_ref[mode])
            by_task[key] = audited
            studied = layers.study(initial, d_cat, v_cat, g_cat, mode, policies)
            _verify_projection(mode, studied, layers_by_mode_ref[mode])
            sparse_by_task[key] = studied
    payload = {
        "schema": "staging-transfer-audit-v1",
        "scope": "CPU simulation only; no live staging, transfer, or latency measurement",
        "expected_summary_provenance": expected_prov,
        "input_sha256": {
            "report": ss._sha_file(report_p),
            "archive": ss._sha_file(archive_p),
            "summary": ss._sha_file(summary_p),
            "audit": audit_digest,
            "layers": layers_digest,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "by_task": by_task,
        "sparse_by_task": sparse_by_task,
    }
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ss.sq.OUTPUT)
    parser.add_argument("--archive", type=Path, default=ss.sq.ARCHIVE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--layers", type=Path, default=DEFAULT_LAYERS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = evaluate(args.report, args.archive, args.summary, args.audit, args.layers)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
