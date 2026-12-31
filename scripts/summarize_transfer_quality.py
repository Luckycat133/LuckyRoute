#!/usr/bin/env python3
"""Verify the held-out transfer suffix and compute paired quality contrasts.

A mask alias reuses its measured forward pass. It is never counted as a
second observation. The fixed-route stress study is a separate estimand.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import transfer_quality as trial
from benchmarks import verification_quality as quality
from luckyroute._safety import atomic_write_text
from luckyroute.policy_controller import Limits, Policy, PolicyController
from luckyroute.logical_routing import _make_masks
from scripts import summarize_quality as stats

PRIMARY = ROOT / "benchmarks/results/verification_quality.json"
PAIRS = (
    ("paid", "mass_guard"), ("subset_rank", "paid"), ("subset_frequency", "subset_rank"),
    ("subset_frequency", "paid"), ("subset_frequency", "mass_guard"),
    ("sorted_mass", "paid"), ("sorted_mass", "subset_rank"),
    ("sorted_frequency", "sorted_mass"), ("sorted_frequency", "subset_frequency"),
    ("prior", "mass_guard"), ("prior", "local_short"), ("prior", "local_long"),
    ("local_short", "mass_guard"), ("local_medium", "mass_guard"), ("local_long", "mass_guard"),
    ("selected_short", "local_short"), ("selected_medium", "local_medium"), ("selected_long", "local_long"),
    ("selected_short", "prior"), ("selected_medium", "prior"), ("selected_long", "prior"),
    ("corrupt_raw", "local_medium"), ("corrupt_selected", "local_medium"), ("corrupt_selected", "corrupt_raw"),
    ("arithmetic_blocks", "arithmetic_tokens"), ("arithmetic_blocks", "prior"),
    ("arithmetic_blocks", "mass_guard"), ("arithmetic_blocks", "local_long"),
)


def _fingerprints(report, primary, extra):
    for key in ("dataset", "text_sha256", "versions", "hardware"):
        if report[key] != primary[key]:
            raise ValueError(f"changed {key}")
    for key in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        if report["files"][key] != primary["files"][key]:
            raise ValueError(f"changed {key}")
    for path in (quality.GRID, quality.PROFILE, quality.HEAD, quality.THRESHOLDS,
                 Path(quality.__file__), Path(quality.mass_guard.__file__),
                 ROOT / "scripts/replay_verification.py", *extra):
        if report["files"].get(path.name) != quality.digest(path.read_bytes()):
            raise ValueError(f"changed input {path.name}")


def validate_probe(probe, counts_path=trial.stress.CONFIRMATION):
    """Cross-check native union totals from the anonymous count archive."""
    primary = json.loads(PRIMARY.read_text())
    _fingerprints(probe, primary, [Path(trial.__file__), Path(trial.placement.__file__), Path(trial.priority.__file__)])
    resident, _, _ = quality.masks_and_penalties()
    n, length = trial.FIT_SPANS + trial.TEST_SPANS, trial.LENGTH
    rows, _ = stats.validate_report(probe, ("exact",), trial.START, trial.STRIDE, quality.mass_threshold(),
                                    quality.digest(resident.tobytes()), int(resident.sum()), n_spans=n)
    hashes = probe.get("span_sha256_le_i64", [])
    if (len(hashes) != n or len(set(hashes)) != n
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
        raise ValueError("need distinct native span fingerprints")
    if any(k in probe for k in ("fixed_key_matching", "layout_for", "extra_masks_sha256_u8")):
        raise ValueError("expected a native-only probe")
    counts, identity = trial.read_counts(counts_path)
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("invalid route fingerprint")
    totals = counts.reshape(n, length // trial.stress.CHUNK, *resident.shape).sum(axis=1)
    cold = totals[:, ~resident].sum(axis=1)
    if not np.array_equal(cold, [row["exact"]["cold_union"] for row in rows]):
        raise ValueError("native counts disagree with forward pass")
    return trial.plan_from_archive(counts_path)


def audit_candidate_profiles(plan, report, counts_path):
    """Round-trip screened rosters through the controller and serving slot parser.

    This checks configuration equivalence only. The study has no matched
    decoding rates, so staging is intentionally outside this interface.
    """
    stress = trial.stress
    counts, _ = trial.read_counts(counts_path)
    source = {k: (values, n) for k, values, n in stress.priors() if k in ("rotate_0", "rotate_16")}
    caps, tau = stress.LAYOUT, report["tv_limit"]
    local = Policy("local", report["files"]["model.safetensors.index.json"], "language",
                   caps, (0.,)*40, (1.,)*40, 1., 7, 0)
    # No approval thresholds inferred from outcomes. This audit only nominates.
    limits = Limits(384, (18800640,)*40, sum(caps)*18800640, (0.,)*40,
                    129280, report["target_sha256_le_i64"], 0., 0., tv_ceiling=tau)
    controller = PolicyController(local, limits)
    prior = replace(local, host="source", max_gate_tv=tau)
    cases = [(f"selected_{k}", k, n, "rotate_0") for k, n in zip(trial.AUTO, stress.PROBES)]
    cases.append(("corrupt_selected", "corrupt", 512, "rotate_16"))
    hashes = dict(report.get("extra_masks_sha256_u8", {}), mass_guard=report["mask_sha256_u8"])
    out = {}
    for name, label, n, condition in cases:
        table, blocks = source[condition]
        candidate, fit = controller.nominate_screened(
            prior, table, counts[:n//stress.CHUNK],
            source_blocks=blocks, local_blocks=n//stress.WIDTH)
        profile = candidate.mass_profile()
        slots = _make_masks(profile["logical_residents"], profile["caps_050"], 40, 384)
        mask_hash = quality.digest((np.stack(slots) >= 0).tobytes())
        if (fit != plan["fit"][label] or profile["max_gate_tv"] != tau
                or mask_hash != hashes[plan["aliases"][name]]):
            raise ValueError("controller and measured roster differ")
        out[name] = mask_hash
    if controller.begin_step(1).policy != local:
        raise ValueError("unmeasured proposal crossed a step boundary")
    return {"mask_sha256_u8": out, "staged": False,
            "scope": "CPU configuration agreement only. No paired live rates for these proposals."}


def summarize(probe, report, counts_path=trial.stress.CONFIRMATION):
    plan, layouts = validate_probe(probe, counts_path)
    modules = (trial.stress, trial.tie_transfer, trial.placement_transfer, trial.paid_guard, trial.subset_guard)
    _fingerprints(report, probe, [Path(trial.__file__), counts_path, trial.stress.COUNTS, trial.stress.PILOT,
                                  *(Path(m.__file__) for m in modules)])
    offset = trial.START + trial.FIT_SPANS * trial.STRIDE
    modes = (*trial.BASE, *layouts)
    rows, length = stats.validate_report(
        report, modes, offset, trial.STRIDE, probe["tv_limit"], probe["mask_sha256_u8"],
        probe["logical_resident_slots"], n_spans=trial.TEST_SPANS)
    masks = {name: quality.digest(hot.tobytes()) for name, (hot, _) in layouts.items()}
    if (report.get("fixed_key_matching") != plan or report.get("extra_masks_sha256_u8", {}) != masks
            or report.get("layout_for", {}) != {m: m for m in layouts}):
        raise ValueError("mismatched mask, alias or selection plan")
    if report.get("span_sha256_le_i64") != probe["span_sha256_le_i64"][trial.FIT_SPANS:]:
        raise ValueError("scored suffix mismatch")
    for row, original in zip(rows, probe["spans"][trial.FIT_SPANS:]):
        native, ref = row["exact"], original["exact"]
        if (any(native[key] != ref[key] for key in ("cold_union", "cold_assignments", "top1"))
                or abs(native["nll"] - ref["nll"]) > 1e-6):
            raise ValueError("native control changed across runs")
        for name in modes[1:]:
            if row[name]["max_gate_tv"] > report["tv_limit"] + 2e-6:
                raise ValueError(f"{name} exceeds TV ceiling")
    # Name all planned comparisons, including equality due to exact mask aliases.
    aliases = plan["aliases"]
    lookup = [dict(row, **{k: row[v] for k, v in aliases.items()}) for row in rows]
    comparisons = [
        dict(stats.paired_bootstrap(lookup, a, b), same_execution=aliases.get(a, a) == aliases.get(b, b))
        for a, b in PAIRS
    ]
    return {
        "evidence": report["evidence"], "model": report["model"],
        "note": "Descriptive paired span intervals. Alias rows share an execution. No adjustment for multiplicity.",
        "bootstrap": report["bootstrap"], "native_checks": report["native_consistency_checks"],
        "pilot_spans": trial.FIT_SPANS, "scored_spans": trial.TEST_SPANS, "length": length,
        "tv_limit": report["tv_limit"], "plan": plan, "unique_policies": len(modes),
        "controller": audit_candidate_profiles(plan, report, counts_path),
        "aggregates": quality.summarize(lookup, length), "comparisons": comparisons,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", type=Path, default=trial.stress.CONFIRMATION)
    ap.add_argument("--probe", type=Path, default=trial.PROBE)
    ap.add_argument("--input", type=Path, default=trial.REPORT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check-probe", action="store_true")
    args = ap.parse_args()
    raw = json.loads(args.probe.read_text())
    if args.check_probe:
        selection, _ = validate_probe(raw, args.counts)
        print(json.dumps(selection, indent=2, allow_nan=False))
    else:
        payload = json.dumps(summarize(raw, json.loads(args.input.read_text()), args.counts),
                             indent=2, allow_nan=False) + "\n"
        if args.out:
            atomic_write_text(args.out, payload)
        else:
            print(payload, end="")
