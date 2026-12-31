#!/usr/bin/env python3
"""Cross-check controlled teacher-forced policy transfer one family at a time."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import family_quality as exp, verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import summarize_quality as stats

PAIRS = (
    ("uniform_recover", "uniform"), ("parallel", "parallel_first"),
    ("parallel", "uniform_recover"), ("parallel", "uniform"),
    ("paid", "parallel"), ("sorted_frequency", "paid"), ("sorted_frequency", "parallel"),
)


def summarize_one(key, report, archive):
    spec = exp.MODELS[key]
    schedule = dict(offset=exp.START, stride=exp.STRIDE, length=exp.LENGTH, pilot=exp.PILOT,
                    calibration=exp.CALIBRATE, scored=exp.TEST)
    if (report.get("model") != spec.title or report.get("complete") is not True
            or report.get("layers") != spec.layers or report.get("experts") != spec.experts
            or report.get("top_k") != spec.k or report.get("width") != exp.WIDTH
            or report.get("schedule") != schedule or report["gate_name"] not in spec.gate_names
            or report["physical_offload_fraction"] != (exp.FRACTION if key == "glm53" else None)):
        raise ValueError("family, geometry or schedule mismatch")
    baseline = json.loads((exp.RESULTS / "verification_quality.json").read_text())
    if (report["text_sha256"] != baseline["text_sha256"] or report["hardware"] != baseline["hardware"]
            or any(report["versions"][n] != baseline["versions"][n] for n in ("omlx", "mlx"))):
        raise ValueError("unexpected host, runtime or corpus")
    files = report["files"]
    for path in [archive, *exp.sources()]:
        if files.get(path.name) != quality.digest(path.read_bytes()):
            raise ValueError(f"changed {path.name}")
    required = ["config.json", "model.safetensors.index.json", "tokenizer_config.json"]
    required.extend(["tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py"]
                    if key == "qwen4" else ["tokenizer.json"])
    if (any(not re.fullmatch("[0-9a-f]{64}", files.get(k, "")) for k in required)
            or not re.fullmatch("[0-9a-f]{64}", report.get("gate_source_sha256", ""))):
        raise ValueError("missing model, tokenizer or gate source fingerprint")
    checks = report["control_checks"]
    if len(checks) != exp.TOTAL or report["exact_forward_matches"] != exp.TOTAL:
        raise ValueError("missing exact control")
    for row in checks:
        if (not 0 <= row["max_weight_error"] <= 2.e-6 or type(row["tied_rows"]) is not int
                or not 0 <= row["tied_rows"] <= spec.layers * exp.LENGTH):
            raise ValueError("invalid native gate diagnostic")

    with np.load(archive, allow_pickle=False) as arc:
        _, plan = exp.controls(spec, arc["pilot_counts"], arc["critical_tv"], arc["critical_penalty"])
        hashes = arc["span_sha256"].tolist()
    if (len(hashes) != exp.TOTAL or len(set(hashes)) != exp.TOTAL
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or hashes != report.get("span_sha256_le_i64")):
        raise ValueError("repeated or mismatched spans")
    if (plan != report.get("plan") or report.get("calibration_recount") != {
            "exact": plan["calibration_native"], "uniform": plan["calibration_matched"],
            "parallel": plan["calibration_target"]}):
        raise ValueError("different calibration or placement")
    spans = report["spans"]
    if len(spans) != exp.TEST:
        raise ValueError("incomplete scored spans")
    for row in spans:
        stats._check_geometry(row, exp.fr.MODES, exp.LENGTH, plan["tau"],
                              layers=spec.layers, k=spec.k, vocab=spec.vocab)
        for mode, vals in row.items():
            if not mode.startswith("uniform") and vals["max_gate_tv"] > plan["tau"] + 2.e-6:
                raise ValueError("TV ceiling exceeded")
    aggregates = stats.checked_summary(spans, exp.LENGTH, report["summary"])
    return {
        "plan": plan, "schedule": schedule,
        "native_forward_matches": report["exact_forward_matches"],
        "max_weight_error": max(c["max_weight_error"] for c in checks),
        "tied_rows": sum(c["tied_rows"] for c in checks),
        "checked_rows": exp.TOTAL * exp.LENGTH * spec.layers,
        "aggregates": aggregates,
        "comparisons": [stats.paired_bootstrap(spans, c, b) for c, b in PAIRS],
    }


def summarize(keys, directory=None):
    out = {}
    for key in keys:
        raw, archive = exp.paths(key)
        if directory:
            raw, archive = directory / raw.name, directory / archive.name
        out[exp.MODELS[key].title] = summarize_one(key, json.loads(raw.read_text()), archive)
    return {
        "evidence": "Controlled teacher forcing on GPU with simulated residency. No timing inference.",
        "note": "Within-model only. Paired 95% intervals resample spans, without a multiplicity correction.",
        "bootstrap": {"unit": "span", "seed": stats.BOOT_SEED, "draws": stats.BOOT_REPS},
        "models": out,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=list(exp.MODELS))
    ap.add_argument("--directory", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = summarize([args.family] if args.family else exp.MODELS, args.directory)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
