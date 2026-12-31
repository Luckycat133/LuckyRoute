#!/usr/bin/env python3
"""Hypothetical fixed-duration score-sensitivity bounds across paired studies."""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import accumulate
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import summarize_code as code, summarize_counterbalanced as gsm, summarize_prior_serving as prior

HEX64 = re.compile(r"^[0-9a-f]{64}$")
SCOPE = (
    "Hypothetical fixed-duration sensitivity diagnostic, not a re-execution, confidence interval, "
    "or causal bound. Request durations stay fixed at observed wall-clock times; counterfactual "
    "completion times are unobserved. Programming contrasts allow only revoking observed passes, "
    "coupling identical program_sha256 digests within the same task across policies while keeping "
    "distinct tasks independent. Arithmetic and prior contrasts allow only converting truncated "
    "non-passes into passes at recorded truncation times. Summary output omits task IDs, source, "
    "digests, and file paths."
)


def _rational(value) -> Fraction:
    if not isinstance(value, bool) and isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(str(value))
    raise ValueError(f"expected finite numeric value, got {value!r}")


def signed_envelope(initial, coefficients) -> dict:
    """Exact min/max envelope for subsets of at most m edits (m = 0..n)."""
    if isinstance(coefficients, (str, bytes)):
        raise ValueError("coefficients must be a numeric iterable")
    init = _rational(initial)
    vals = [_rational(c) for c in coefficients]
    neg, pos = sorted(c for c in vals if c < 0), sorted((c for c in vals if c > 0), reverse=True)
    lows = list(accumulate(neg + [Fraction(0)] * (len(vals) - len(neg)), initial=init))
    highs = list(accumulate(pos + [Fraction(0)] * (len(vals) - len(pos)), initial=init))
    if init > 0:
        tie = next((m for m, v in enumerate(lows) if v <= 0), None)
        rev = next((m for m, v in enumerate(lows) if v < 0), None)
    elif init < 0:
        tie = next((m for m, v in enumerate(highs) if v >= 0), None)
        rev = next((m for m, v in enumerate(highs) if v > 0), None)
    else:
        tie, rev = 0, None
    return {
        "observed": float(init), "minimum": float(lows[-1]), "maximum": float(highs[-1]),
        "minimum_edits_to_tie_or_reverse": tie, "minimum_edits_to_reverse": rev,
        "bounds_by_edits": [[float(lo), float(hi)] for lo, hi in zip(lows, highs)],
    }


def _parse_row(entry, *, is_code: bool) -> tuple[Fraction, bool, bool, str | None]:
    if not isinstance(entry, dict) or not isinstance(entry.get("score"), dict):
        raise ValueError("each task record must be a dict with a score dict")
    duration, score = _rational(entry.get("total_s")), entry["score"]
    ok, cut = score.get("correct"), score.get("truncated")
    if duration <= 0 or not isinstance(ok, bool) or not isinstance(cut, bool) or (ok and cut):
        raise ValueError("invalid duration or score flags")
    if not is_code:
        if "program_sha256" in score:
            raise ValueError("program_sha256 is permitted only for programming")
        return duration, ok, cut, None
    sha = score.get("program_sha256")
    valid = isinstance(sha, str) and bool(HEX64.fullmatch(sha))
    if (ok and not valid) or (not ok and sha is not None and not valid):
        raise ValueError("invalid program_sha256")
    return duration, ok, cut, sha


def pair(control: dict, candidate: dict, *, kind: str) -> dict:
    """Compute fixed-duration rate and count sensitivity envelopes for one contrast."""
    if kind not in ("programming", "arithmetic", "prior"):
        raise ValueError(f"unsupported study kind: {kind!r}")
    if (not isinstance(control, dict) or not isinstance(candidate, dict) or not control
            or any(not isinstance(k, str) or not k for k in (*control, *candidate))
            or set(control) != set(candidate)):
        raise ValueError("control and candidate must share non-empty string task IDs")
    is_code, keys = kind == "programming", list(control)
    ctrl = {k: _parse_row(control[k], is_code=is_code) for k in keys}
    cand = {k: _parse_row(candidate[k], is_code=is_code) for k in keys}
    w_ctrl = Fraction(60) / sum((r[0] for r in ctrl.values()), Fraction(0))
    w_cand = Fraction(60) / sum((r[0] for r in cand.values()), Fraction(0))
    edits: dict[tuple[str, str], tuple[Fraction, Fraction]] = {}
    both_pass = shared_pass = 0
    for k in keys:
        _, ok_a, cut_a, sha_a = ctrl[k]
        _, ok_b, cut_b, sha_b = cand[k]
        if is_code and sha_a is not None and sha_a == sha_b and ok_a != ok_b:
            raise ValueError("identical task and program_sha256 cannot disagree on correctness")
        both_pass += int(ok_a and ok_b)
        items = (
            [((k, sha_a), w_ctrl, 1)] * ok_a + [((k, sha_b), -w_cand, -1)] * ok_b
            if is_code else
            [(("control", k), -w_ctrl, -1)] * cut_a + [(("candidate", k), w_cand, 1)] * cut_b
        )
        shared_pass += int(is_code and ok_a and ok_b and sha_a == sha_b)
        for key, dr, dc in items:
            pr, pc = edits.get(key, (Fraction(0), Fraction(0)))  # type: ignore[arg-type]
            edits[key] = (pr + dr, pc + dc)  # type: ignore[index]
    hits_a, cuts_a = sum(r[1] for r in ctrl.values()), sum(r[2] for r in ctrl.values())
    hits_b, cuts_b = sum(r[1] for r in cand.values()), sum(r[2] for r in cand.values())
    return {
        "total_pairs": len(keys), "both_pass": both_pass, "shared_passing_programs": shared_pass,
        "counts": {"control": {"correct": hits_a, "cuts": cuts_a},
                   "candidate": {"correct": hits_b, "cuts": cuts_b}},
        "rate": signed_envelope(hits_b * w_cand - hits_a * w_ctrl, [r for r, _ in edits.values()]),
        "count": signed_envelope(hits_b - hits_a, [c for _, c in edits.values()]),
    }


def _compact(env: dict) -> dict:
    bounds = env["bounds_by_edits"]
    budgets = list(range(min(9, len(bounds)))) + ([len(bounds) - 1] if len(bounds) > 9 else [])
    return {**env, "edit_budgets": budgets, "bounds_by_edits": [bounds[m] for m in budgets]}


def summarize(directory: Path) -> dict:
    """Validate all three live studies and return compact sensitivity diagnostics."""
    directory = Path(directory)
    halves = [json.loads((directory / f"numeric_half_{i}.json").read_text()) for i in range(2)]
    contrasts = {}
    for kind, module in (("arithmetic", gsm), ("programming", code), ("prior", prior)):
        data = json.loads((directory / module.study.OUTPUT.name).read_text())
        report = module.summarize(data, module.study.read_plan() if module is prior else halves)
        fixed, control, treatment = module.study.ARMS
        arms = {name: [r for r in data["runs"] if r["mode"] == name] for name in module.study.ARMS}
        study_out = {}
        for base, cand in ((control, treatment), (fixed, control), (fixed, treatment)):
            name, a, b = f"{cand}_vs_{base}", arms[base], arms[cand]
            if (len(a) != 12 or len(b) != 12
                    or any(x["block"] != y["block"] or x["block"] != i
                           or list(x["prompts"]) != list(y["prompts"])
                           for i, (x, y) in enumerate(zip(a, b)))):
                raise ValueError("expected twelve matched groups in manifest order")
            pool_a = {k: row for run in a for k, row in run["prompts"].items()}
            pool_b = {k: row for run in b for k, row in run["prompts"].items()}
            if len(pool_a) != sum(len(r["prompts"]) for r in a):
                raise ValueError("duplicate prompt across blocks")
            res = pair(pool_a, pool_b, kind=kind)
            if abs(res["rate"]["observed"] - report["paired_comparisons"][name]["correct_per_minute_diff"]) > 1e-9:
                raise ValueError(f"observed rate diff mismatch for {kind}:{name}")
            study_out[name] = {**res, "rate": _compact(res["rate"]), "count": _compact(res["count"])}
        contrasts[kind] = study_out
    return {"scope": SCOPE, "contrasts": contrasts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=ROOT / "benchmarks/results")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(summarize(args.directory), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
