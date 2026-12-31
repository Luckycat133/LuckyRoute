#!/usr/bin/env python3
"""Bind the history teacher forwards to the CPU-only replacement replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import history_quality as exp, verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import replay_history as replay, summarize_quality as stats, summarize_transfer_quality as transfer

PAIRS = (("light", "fixed"), ("moving", "fixed"), ("matched", "fixed"),
         ("fast", "fixed"), ("matched", "moving"), ("light", "matched"))


def paired_loads(candidate, control):
    """Paired intervals for ratios of total counts, conditional on one start per span."""
    n = len(candidate)
    if not n or n != len(control):
        raise ValueError("expected equal numbers of request sets")
    draws = np.random.default_rng(stats.BOOT_SEED).integers(0, n, (stats.BOOT_REPS, n))
    paired = {}
    for k in ("demands", "initial", "logical", "lru", "lfu", "offline"):
        a, b = (np.array([r[k] for r in vals]) for vals in (candidate, control))
        if (a < 0).any() or (b <= 0).any():
            raise ValueError("invalid count for ratio")
        ratios = a[draws].sum(axis=1) / b[draws].sum(axis=1)
        paired[k] = {"ratio": float(a.sum() / b.sum()),
                     "ci95": np.percentile(ratios, [2.5, 97.5]).tolist()}
    return paired


def verify_starts(report):
    hashes = report.get("span_sha256_le_i64", [])
    if (len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS or
            any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes)):
        raise ValueError("invalid span identities")
    # Earlier runs used the same tokenizer, count, length and stride.
    # Include each span's first context token in the non-overlap check.
    for offset in (8192, 10240, 12288, 14336):
        d = abs(exp.START - offset) % exp.STRIDE
        if min(d, exp.STRIDE-d) <= replay.LENGTH:
            raise ValueError("overlapping WikiText intervals")


def check_sets(rows, archive, setup, fit, baseline):
    profiles = {}
    with np.load(archive, allow_pickle=False) as data:
        if data["modes"].tolist() != list(exp.MODES):
            raise ValueError("policy order differs")
        digests = data["mask_sha256"]
        if digests.shape != (len(exp.MODES), exp.SPANS):
            raise ValueError("missing per-span eligibility hashes")
        votes, need = (replay.unpack(data[n], len(exp.MODES), exp.SPANS) for n in ("votes", "demand"))
    if not np.array_equal(votes[0], need[0]) or any(
            not np.array_equal(votes[0, :, :, 0], v[:, :, 0]) for v in votes[1:]):
        raise ValueError("control or first layer votes changed")
    for i, name in enumerate(exp.MODES):
        configs = replay.schedules(*setup[name])
        counts = replay.measure(need[i], votes[i], fit, configs)
        for s, row in enumerate(rows):
            masks = (np.broadcast_to(baseline, votes[i, s].shape) if name == "exact"
                     else replay.moving_mask(votes[i, s], fit, configs))
            if digests[i, s] != quality.digest(masks.tobytes()):
                raise ValueError("logical roster history differs from measured eligibility")
            m = row[name]
            if m["max_gate_tv"] > setup[name][1] + 2.e-6:
                raise ValueError("per-mode gate ceiling exceeded")
            expected = (int((need[i, s] & ~baseline).sum()) if name == "exact"
                        else counts["spans"][s]["initial"])
            if expected != m["cold_union"]:
                raise ValueError("saved unions differ from GPU counters")
        profiles[name] = counts
    return profiles


def summarize(report, archive=exp.ARCHIVE):
    initial, _, _ = quality.masks_and_penalties()
    primary = json.loads(transfer.PRIMARY.read_text())
    transfer._fingerprints(report, primary, [archive, *exp.sources()])
    rows, length = stats.validate_report(report, exp.MODES, exp.START, exp.STRIDE, replay.TAU,
                                         quality.digest(initial.tobytes()), int(initial.sum()), n_spans=exp.SPANS)
    verify_starts(report)
    development = json.loads(exp.DEV.read_text())
    if json.loads(json.dumps(replay.evaluate())) != development:
        raise ValueError("development replay changed")
    settings = exp.settings(development["calibration"])
    prior = replay.prior()
    h = quality.digest(replay.rank_mask(prior, replay.stress.LAYOUT).tobytes())
    plan = {"initial_mask": h, "settings": {k: list(v) for k, v in settings.items()},
            "window": replay.WINDOW, "calibration": development["calibration"]}
    if (plan != report["fixed_key_matching"] or report["extra_masks_sha256_u8"] != {exp.LAYOUT: h}
            or report["layout_for"] != {m: exp.LAYOUT for m in exp.MODES[1:]}):
        raise ValueError("wrong history settings or initial roster")
    replacement = check_sets(rows, archive, settings, prior, initial)
    # Never mix the raw exact arm's historical-mask diagnostics with the
    # common-start replay. Compare raw losses and paired replacement separately.
    metrics = {k: {n: v for n, v in row.items() if not n.startswith("cold_")}
               for k, row in report["summary"].items()}
    pairs = []
    for a, b in PAIRS:
        loss = {k: v for k, v in stats.paired_bootstrap(rows, a, b).items() if not k.startswith("cold_")}
        pairs.append(dict(loss, loads=paired_loads(replacement[a]["spans"], replacement[b]["spans"])))
    return {
        "model": report["model"], "settings": plan, "schedule": report["span_schedule"],
        "native_gate_checks": report["native_consistency_checks"],
        "gpu_teacher_forcing": metrics,
        "cpu_simulation": replacement,
        "note": "Each span resets to the same pilot roster. Replacements use unit-size, pinned blocks. "
                "Loads exclude initial placement. Offline has future access. No measured latency.",
        "bootstrap": {"unit": "paired spans", "draws": stats.BOOT_REPS, "seed": stats.BOOT_SEED},
        "comparisons": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=exp.REPORT)
    parser.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = summarize(json.loads(args.report.read_text()), args.archive)
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
