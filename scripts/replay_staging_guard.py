from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import staging_guard as sg
from luckyroute._safety import atomic_write_text
from luckyroute import staging_utility as su
from scripts import replay_staging_cross as cross
from scripts import replay_staging_utility as u
from scripts import summarize_staging as ss

rs = u.rs
replay = u.replay

UTILITY_REPORT = ROOT / "benchmarks/results/staging_utility.json"
CROSS_REPORT = ROOT / "benchmarks/results/staging_cross.json"
POLICY_KEYS = (
    "wiki:exact",
    "wiki:mass_guard",
    "math:exact",
    "math:mass_guard",
    "code:exact",
    "code:mass_guard",
)
LIMITS = (None, 3, 10, 30)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_limit(base_eval, v_eval, h_eval, thresholds, choices, benefit, cost, limit, layer_limit=None):
    per_span = sg.replay(
        base_eval, v_eval, h_eval, thresholds, choices, benefit=benefit, cost=cost, limit=limit, layer_limit=layer_limit
    )
    if len(per_span) != 12:
        raise ValueError(f"Expected 12 spans, got {len(per_span)}")
    for r in per_span:
        if int(r["min_j100"]) > min(0, int(r["j100"])):
            raise ValueError(f"min_j100 {r['min_j100']} > min(0, j100={r['j100']})")
    j_vals = [int(row["j100"]) for row in per_span]
    neg = sum(1 for v in j_vals if v < 0)
    min_j = min((int(row["min_j100"]) for row in per_span), default=0)
    if limit is not None and min_j < -100 * limit:
        raise ValueError(f"min_j100 {min_j} < {-100 * limit} for limit={limit}")
    for row in per_span:
        exp_j = benefit * int(row["hits"]) - 100 * int(row["waste"]) - cost * int(row["projections"])
        if int(row["j100"]) != exp_j:
            raise ValueError(f"j100 mismatch: {row['j100']} != {exp_j}")
    result = {
        "limit": limit,
        "hits": sum(int(r["hits"]) for r in per_span),
        "waste": sum(int(r["waste"]) for r in per_span),
        "projections": sum(int(r["projections"]) for r in per_span),
        "demand": sum(int(r["demand"]) for r in per_span),
        "stopped": sum(int(r["stopped"]) for r in per_span),
        "clipped": sum(int(r["clipped"]) for r in per_span),
        "j100": sum(j_vals),
        "min_j100": min_j,
        "negative_spans": neg,
        "per_span": per_span,
    }

    if layer_limit is not None:
        for row in per_span:
            val = int(row["min_layer_j100"])
            if not (-100 * layer_limit <= val <= 0):
                raise ValueError(f"min_layer_j100 out of range: {val}")
            retired = int(row["retired"])
            if not (0 <= retired <= 39):
                raise ValueError(f"retired out of range: {retired}")
            if int(row["waste"]) > int(row["demand"]) // 20:
                raise ValueError("waste exceeds demand//20")
        result.update(
            layer_limit=layer_limit,
            retired=sum(int(r["retired"]) for r in per_span),
            min_layer_j100=min(int(r["min_layer_j100"]) for r in per_span),
        )
    return result


def study(initial, d_mode, v_mode, g_mode, policy):
    fit_spans = rs.exp.FIT
    before = np.stack([replay.pf.lfu_residents(x, initial) for x in d_mode])
    base = (d_mode & ~before).sum(axis=-1)
    recent = np.stack([replay.pf.history_scores(span)[0] > 0 for span in d_mode])
    previous = np.zeros_like(v_mode, dtype=bool)
    previous[:, 1:] = v_mode[:, :-1] > 0
    rankers_out, _, _, fit_digests = rs._fit_rankers(
        d_mode, initial, v_mode, g_mode, before, recent, previous, fit_spans
    )
    if policy.get("fit_sha256") != fit_digests["additive"]:
        raise ValueError("fit_sha256 mismatch against additive digest")
    vals, hits, _ = rankers_out["additive"]
    v_b, h_b = vals[..., : u.SLOTS], hits[..., : u.SLOTS]
    thresholds = su.menu(policy["cutoff"])
    records_out = []
    for rec in policy["records"]:
        choices = tuple(int(c) for c in rec["choices"])
        benefit = int(rec["benefit"])
        cost = int(rec["cost"])
        runs = [
            _run_limit(base[fit_spans:], v_b[fit_spans:], h_b[fit_spans:], thresholds, choices, benefit, cost, lim)
            for lim in LIMITS
        ]
        unlim = runs[0]
        stored_spans = rec["per_span"]
        if len(unlim["per_span"]) != len(stored_spans):
            raise ValueError("per_span length mismatch")
        for got, exp in zip(unlim["per_span"], stored_spans):
            for k in ("hits", "waste", "demand", "projections"):
                if int(got[k]) != int(exp[k]):
                    raise ValueError(f"unlimited mismatch on {k}")
        if int(unlim["j100"]) != int(rec["test_actual"]):
            raise ValueError("unlimited j100 sum != test_actual")
        local_runs = [
            _run_limit(base[fit_spans:], v_b[fit_spans:], h_b[fit_spans:], thresholds, choices, benefit, cost, 10, local)
            for local in (2, 3, 5, 10)
        ]
        for lr in local_runs:
            if [int(r["demand"]) for r in lr["per_span"]] != [int(r["demand"]) for r in unlim["per_span"]]:
                raise ValueError("per_span demand mismatch vs unlim")
        records_out.append({"benefit": benefit, "cost": cost, "runs": runs, "layer_limits": local_runs})
    return records_out


def evaluate(utility_path: Path = UTILITY_REPORT, cross_path: Path = CROSS_REPORT) -> Dict[str, Any]:
    initial, wd, wv, wg = rs.training_wiki()
    z = ss.load(ss.sq.OUTPUT, ss.sq.ARCHIVE)
    if not np.array_equal(initial, z["initial"]):
        raise ValueError("initial mask mismatch between training_wiki and archive")
    util_doc = json.loads(utility_path.read_text(encoding="utf-8"))
    cross_doc = json.loads(cross_path.read_text(encoding="utf-8"))
    util_policies = util_doc["policies"]
    cross_policies = cross_doc["policies"]
    digests = {
        "staging_utility.json": _sha_file(utility_path),
        "staging_cross.json": _sha_file(cross_path),
        "replay_staging.py": _sha_file(Path(rs.__file__)),
        "guard_driver": _sha_file(Path(__file__)),
        "staging_guard.py": _sha_file(Path(sg.__file__)),
        "staging_utility.py": _sha_file(Path(su.__file__)),
        "replay_staging_cross.py": _sha_file(Path(cross.__file__)),
        "summarize_staging.py": _sha_file(Path(ss.__file__)),
        "archive_output": _sha_file(Path(ss.sq.OUTPUT)),
        "archive_file": _sha_file(Path(ss.sq.ARCHIVE)),
    }
    policies: Dict[str, List[Dict[str, Any]]] = {}
    fit_n = rs.exp.FIT
    for mi, mode in enumerate(ss.la.MODES):
        w_pol = util_policies[mode]
        cross.verify_frozen(w_pol, w_pol)
        recs = w_pol["records"]
        if len(recs) != 12 or len({(r["benefit"], r["cost"]) for r in recs}) != 12:
            raise ValueError(f"Expected 12 unique records for wiki:{mode}")
        res = study(initial, wd[mi], wv[mi], wg[mi], w_pol)
        policies[f"wiki:{mode}"] = res
    for ci, cname in enumerate(ss.sq.CORPORA):
        for mi, mode in enumerate(ss.la.MODES):
            key = f"{cname}:{mode}"
            c_pol = cross_policies[key]
            cross.verify_frozen(c_pol, util_policies[mode])
            d_cat = np.concatenate([wd[mi, :fit_n], z["demand"][ci, mi]], axis=0)
            v_cat = np.concatenate([wv[mi, :fit_n], z["votes"][ci, mi]], axis=0)
            g_cat = np.concatenate([wg[mi, :fit_n], z["gaps"][ci, mi]], axis=0)
            policies[key] = study(initial, d_cat, v_cat, g_cat, c_pol)
    if set(policies.keys()) != set(POLICY_KEYS):
        raise ValueError(f"Unexpected policies keys: {sorted(policies.keys())}")
    return {
        "schema": "staging-guard-replay-v1",
        "scope": "CPU replay and hypothetical prices only; exploratory offline study.",
        "digests": digests,
        "policies": policies,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CPU guard replay study.")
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
