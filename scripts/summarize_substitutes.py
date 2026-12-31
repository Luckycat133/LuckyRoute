#!/usr/bin/env python3
"""Validate the new text schedules and contrast separate model forwards."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import substitute_quality as trial
from luckyroute._safety import atomic_write_text
from scripts import summarize_quality as stats

BASE = ROOT/"benchmarks/results/verification_quality.json"
PAIRS = (("restricted", "proposal"), ("full", "restricted"), ("exchange", "restricted"),
         ("exchange", "full"), ("restricted", "exact"))
ZERO = ("union_errors", "overlap_errors", "score_errors", "exchange_tv_increases")
RECORDED_RUNTIME_SHA256 = "db2b74f522cf6aed9093d700d46fc6441bca79c280a9ac76abbcf9ec0e65c64c"
RECORDED_RUNTIME_VERSIONS = {
    "omlx": "0.8.9",
    "mlx": "0.32.5",
    "datasets": "5.2.0",
    "tokenizers": "0.23.3",
}


def audit(row):
    n = trial.LAYERS*trial.LENGTH
    if set(row) != set(trial.FIELDS):
        raise ValueError("missing fixed-input diagnostics")
    for key in trial.FIELDS[:10]:
        if type(row[key]) is not int or not 0 <= row[key] <= n:
            raise ValueError("invalid fixed-input count")
    for key in trial.FIELDS[10:]:
        if type(row[key]) is not float or not math.isfinite(row[key]):
            raise ValueError("nonfinite or missing fixed-input statistic")
    if any(row[k] for k in ZERO):
        raise ValueError("a route violated the fixed-input contract")
    full, chosen, diff = (row[k] for k in trial.FIELDS[:3])
    if (not abs(full-chosen) <= diff <= full+chosen or row["full_tv_increases"] > full
            or row["full_strict_gains"] > full or row["exchange_strict_gains"] > chosen
            or abs(row["full_tv_delta"]) > full+trial.TOL
            or abs(row["exchange_tv_delta"]) > chosen+trial.TOL
            or row["exchange_tv_delta"] > n*trial.TOL
            or row["exchange_gain"] < -n*trial.TOL
            or row["full_gain"] < row["exchange_gain"]-n*trial.TOL):
        raise ValueError("inconsistent support or gain diagnostics")


def corpus(entries, design):
    if len(entries) != trial.GROUPS:
        raise ValueError("incomplete corpus")
    scores = []
    checks = []
    for record, spec in zip(entries, design["groups"]):
        if (record["span_sha256"] != spec["span_sha256"] or record["native_checks"] != trial.LAYERS
                or set(record) != {"span_sha256", "native_checks", "scores", "check"}):
            raise ValueError("wrong teacher inputs or gate checks")
        stats._check_geometry(record["scores"], trial.MODES, trial.LENGTH, 1.)
        audit(record["check"])
        scores.append(record["scores"])
        checks.append(record["check"])
    fixed = {k: sum(r[k] for r in checks) for k in trial.FIELDS}
    n = trial.LAYERS*trial.LENGTH*trial.GROUPS
    return dict(dataset=design["dataset"], positions=trial.LENGTH*trial.GROUPS, layer_rows=n,
                native_checks=trial.GROUPS*trial.LAYERS, at_restricted_inputs=fixed,
                metrics=trial.q.summarize(scores, trial.LENGTH),
                contrasts={f"{a}_vs_{b}": stats.paired_bootstrap(scores, a, b) for a, b in PAIRS})


def _check_base_invariants(data, plan, base):
    if (data.get("complete") is not True or data["plan_sha256"] != trial.FROZEN
            or data["sources"] != trial.sources() or set(data["corpora"]) != set(trial.DATA)
            or data["hot_start_sha256"] != trial.q.digest(trial.hot_start_payload())
            or data["physical_fraction"] != trial.q.RESIDENT_FRACTION
            or data["model"] != base["model"] or data["hardware"] != base["hardware"]
            or data["model_files"] != {k: base["files"][k] for k in
                                       ("config.json", "tokenizer.json", "model.safetensors.index.json")}
            or data["model_files"]["tokenizer.json"] != plan["tokenizer_sha256"]):
        raise ValueError("different experimental inputs, source or runtime")


def summarize(data):
    plan = trial.read_plan()
    base = json.loads(BASE.read_bytes())
    versions = data.get("versions")
    tokenizers_version = versions.get("tokenizers") if isinstance(versions, dict) else None
    if (not isinstance(versions, dict)
            or any(versions.get(k) != v for k, v in base["versions"].items())
            or not isinstance(tokenizers_version, str)
            or not re.fullmatch(r"\d+\.\d+\.\d+", tokenizers_version)):
        raise ValueError("different experimental inputs, source or runtime")
    _check_base_invariants(data, plan, base)
    return dict(plan_sha256=trial.FROZEN, model=data["model"], primary=trial.PRIMARY,
                bootstrap=plan["bootstrap"], scope=plan["scope"],
                corpora={k: corpus(data["corpora"][k], plan["corpora"][k]) for k in trial.DATA})


def summarize_recorded(raw: bytes):
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("raw payload must be bytes")
    raw_bytes = bytes(raw)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != RECORDED_RUNTIME_SHA256:
        raise ValueError("recorded runtime payload digest mismatch")
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid recorded runtime payload")
    versions = data.get("versions")
    if not isinstance(versions, dict) or versions != RECORDED_RUNTIME_VERSIONS:
        raise ValueError("recorded runtime version mismatch")
    plan = trial.read_plan()
    base = json.loads(BASE.read_bytes())
    _check_base_invariants(data, plan, base)
    return dict(
        plan_sha256=trial.FROZEN,
        model=data["model"],
        primary=trial.PRIMARY,
        bootstrap=plan["bootstrap"],
        scope=plan["scope"],
        comparison_scope="within-run-only",
        runtime_mode="recorded_runtime",
        recorded_runtime_sha256=digest,
        recorded_runtime_versions=dict(RECORDED_RUNTIME_VERSIONS),
        corpora={k: corpus(data["corpora"][k], plan["corpora"][k]) for k in trial.DATA},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=trial.OUTPUT)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--recorded-runtime", action="store_true",
                     help="Enable byte-locked archival reanalysis for the pinned recorded runtime.")
    args = cli.parse_args()
    raw = args.input.read_bytes()
    summary = summarize_recorded(raw) if args.recorded_runtime else summarize(json.loads(raw.decode("utf-8")))
    text = json.dumps(summary, allow_nan=False, indent=2, sort_keys=True)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
