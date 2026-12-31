#!/usr/bin/env python3
"""Validate archived Metal recovery records against local source hashes and coverage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ("epoch", "rolling", "pin", "prior")
MAX_PEAK_BYTES = 50_000_000
EXPECTED_DEVICE = "Apple M2 Ultra"
EXPECTED_SEED = 4603

SOURCES = {
    "prior": ("prior_metal.py", "epoch_metal.py", "mass_guard.py", "mass_metal.py",
              "metal_kernels.py", "cache_reference.py", "check_epoch_metal.py", "check_prior_metal.py"),
    "epoch": ("epoch_metal.py", "mass_metal.py", "check_epoch_metal.py"),
    "rolling": ("rolling_reuse.py", "mass_metal.py", "metal_kernels.py",
                "check_epoch_metal.py", "check_rolling_metal.py"),
    "pin": ("pin_metal.py", "pin_reuse.py", "mass_metal.py", "metal_kernels.py", "mass_guard.py",
            "uniform_reuse.py", "check_epoch_metal.py", "check_pin_metal.py"),
}


COVERAGE = {
    "prior": ("changed_positions", "different_from_reset"),
    "epoch": ("changed_vs_call_before_boundary", "changed_vs_call_after_boundary"),
    "rolling": ("changed_vs_call_on_full_width", "changed_vs_unbounded"),
    "pin": ("changed_vs_zero", "positive_cap_vs_unbounded"),
}


def _geometry(mode):
    if mode == "prior":
        from scripts import check_prior_metal
        groups = 3 * sum(1 for _ in check_prior_metal.examples())  # three boosts
        return dict(cases=groups*8*8*3, positions=groups*8*36*3,
                    strided=groups*7*4, commits=groups*8*44)
    if mode == "epoch":
        return dict(cases=1408, positions=6336, strided=616)
    if mode == "rolling":
        return dict(cases=2640, positions=11880, strided=1320)
    from scripts import check_epoch_metal as cases
    layers = [len({0, 1, k, min(24, len(hot)), min(48, len(hot)), len(hot)})
              for _, _, hot, k in cases.examples()]
    widths = (8, 8, 1, 2, 3, 4, 5, 6, 7, 8)
    prefixes = sum(w+1 for w in widths)
    return dict(cases=len(widths)*sum(layers), positions=sum(widths)*sum(layers),
                strided=sum(w % 2 for w in widths)*sum(layers),
                prefix_checks=len(layers)*prefixes, layer_rank_vectors=sum(layers)*prefixes)


def validate_record(mode, record):
    if mode not in MODES or not isinstance(record, dict):
        raise ValueError("invalid experiment or record")
    if (record.get("device") != EXPECTED_DEVICE or type(record.get("seed")) is not int
            or record["seed"] != EXPECTED_SEED):
        raise ValueError(f"{mode}: unexpected device or seed")
    if (mode == "epoch" and record.get("epoch_width") != 8
            or mode == "rolling" and record.get("horizons") != [7, 16, 34]):
        raise ValueError(f"{mode}: invalid retention options")
    hashes = record.get("sha256")
    if not isinstance(hashes, dict) or hashes.keys() != set(SOURCES[mode]):
        raise ValueError(f"{mode}: incorrect source list")
    for name in SOURCES[mode]:
        path = ROOT / ("scripts" if name.startswith("check_") else "luckyroute") / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"{mode}: sha256 mismatch for {name}")
    checks = [record] if mode == "prior" else record.get("checks")
    rules = (None,) if mode == "prior" else (True, False)
    if not isinstance(checks, list) or len(checks) != len(rules):
        raise ValueError(f"{mode}: unexpected number of proposal rules")
    geometry = _geometry(mode)
    weight = ("weights_bitwise_equal_to_whole_epochs" if mode == "epoch"
              else "weights_bitwise_match_serving_kernel")
    for row, uniform in zip(checks, rules):
        if not isinstance(row, dict) or row.get("uniform") is not uniform:
            raise ValueError(f"{mode}: incorrect proposal rule")
        if (row.get("ordered_ids_match_numpy") is not True or row.get(weight) is not True
                or mode == "pin" and row.get("ranks_match_numpy") is not True
                or mode == "prior" and row.get("proposals_match_numpy") is not True):
            raise ValueError(f"{mode}: agreement requires exact boolean true")
        if any(type(row.get(k)) is not int or row[k] != v for k, v in geometry.items()):
            raise ValueError(f"{mode}: geometry mismatch")
        peak = row.get("peak_mlx_bytes")
        if type(peak) is not int or not 0 < peak < MAX_PEAK_BYTES:
            raise ValueError(f"{mode}: invalid peak_mlx_bytes")
        if any(type(row.get(k)) is not int or not 0 < row[k] <= row["positions"] for k in COVERAGE[mode]):
            raise ValueError(f"{mode}: missing coverage")
    return dict(mode=mode, status="ok", cases=len(rules)*geometry["cases"], positions=len(rules)*geometry["positions"])


def run_modes(modes=MODES, results_dir=ROOT/"benchmarks"/"results"):
    summary = []
    for mode in modes:
        if mode not in MODES:
            raise ValueError("unknown recovery mode")
        path = results_dir/f"{mode}_metal.json"
        if not path.is_file():
            raise ValueError(f"missing record {path.name}")
        summary.append(validate_record(mode, json.loads(path.read_text(encoding="utf-8"))))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*", help="defaults to epoch, rolling, pin and prior")
    parser.add_argument("--directory", type=Path, default=ROOT/"benchmarks"/"results")
    args = parser.parse_args()
    print(json.dumps(run_modes(args.modes or MODES, args.directory), indent=2))
