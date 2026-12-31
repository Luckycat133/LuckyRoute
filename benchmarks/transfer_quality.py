#!/usr/bin/env python3
"""Fourth disjoint WikiText schedule for exploratory policy-transfer evaluation.

Use --extract to capture native counts. Freeze decisions using only the first
four spans. Score the remaining twelve with identical prompts and budgets.
Only logical masks and gate selections change. No deployment is performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as quality
from luckyroute import paid_guard, subset_guard, tie_transfer, placement_transfer
from scripts import replay_transfer_stress as stress, replay_placement_transfer as placement
from scripts import replay_subset_priority as priority
from scripts.replay_transfer_guard import read_counts

START, STRIDE, LENGTH = 14336, 8192, 512
FIT_SPANS, TEST_SPANS = 4, 12
PROBE = ROOT / "benchmarks/results/transfer_probe.json"
REPORT = ROOT / "benchmarks/results/transfer_quality.json"
BASE = ("exact", "mass_guard", "paid", "subset_rank", "subset_frequency", "sorted_mass", "sorted_frequency")
AUTO = ("short", "medium", "long")


def roster_plan(probe):
    """Only prologue counts cross this interface, separately from the suffix."""
    if probe.shape != (stress.PILOT_CHUNKS, 40, 384):
        raise ValueError("expected exactly 2048 local pilot positions")
    inventory = {name: (table, blocks) for name, table, blocks in stress.priors()
                 if name in ("rotate_0", "rotate_16")}
    candidates, diagnostics = {}, {}
    src, blocks = inventory["rotate_0"]
    for size, length in zip(AUTO, stress.PROBES):
        rows = probe[:length//stress.CHUNK]
        masks, checks = stress.candidates(src, blocks, rows)
        candidates["local_"+size] = masks["local"]
        candidates["selected_"+size] = masks["selected"]
        diagnostics[size] = checks
    candidates["prior"] = placement_transfer.rank_mask(src, stress.LAYOUT)
    src, blocks = inventory["rotate_16"]
    masks, checks = stress.candidates(src, blocks, probe[:512//stress.CHUNK])
    candidates.update(corrupt_raw=masks["raw"], corrupt_selected=masks["selected"])
    diagnostics["corrupt"] = checks
    # The same two masks as in the serving study, now frozen on a different
    # domain. This is a transfer check and cannot gate an arithmetic rollout.
    observed, tokens, _ = stress.read_pilot()
    candidates["arithmetic_blocks"] = placement_transfer.rank_mask(observed, stress.LAYOUT)
    candidates["arithmetic_tokens"] = placement_transfer.rank_mask(tokens, stress.LAYOUT)

    # Deduplicate by the actual mask, preserving all named comparisons.
    known = {quality.digest(quality.masks_and_penalties()[0].tobytes()): "mass_guard"}
    layouts, aliases = {}, {}
    for name, hot in candidates.items():
        if tuple(hot.sum(axis=1)) != stress.LAYOUT:
            raise ValueError("mismatched local capacities")
        key = quality.digest(hot.tobytes())
        if key not in known:
            known[key] = name
            layouts[name] = hot, np.zeros(hot.shape, dtype=np.float32)
        aliases[name] = known[key]
    plan = dict(aliases=aliases, fit=diagnostics, probe_sha256=quality.digest(probe.tobytes()),
                fit_positions=FIT_SPANS*LENGTH, scored_positions=TEST_SPANS*LENGTH)
    return plan, layouts


def route(xp, mode, z, g, hot, pen, scale, threshold):
    if mode == "paid":
        return paid_guard.select_paid(z, g, hot, quality.K, threshold, quality.WIDTH, xp=xp)
    if mode in ("subset_rank", "subset_frequency"):
        return subset_guard.select_subset(z, g, hot, quality.K, threshold, quality.WIDTH,
                                          frequency=mode == "subset_frequency", xp=xp)
    if mode in ("sorted_mass", "sorted_frequency"):
        return subset_guard.select_sorted(z, g, hot, quality.K, threshold, quality.WIDTH,
                                          frequency=mode == "sorted_frequency", xp=xp)
    if mode not in BASE and mode not in (
            "local_short", "local_medium", "local_long", "selected_short", "selected_medium",
            "selected_long", "prior", "corrupt_raw", "corrupt_selected",
            "arithmetic_blocks", "arithmetic_tokens"):
        raise ValueError(f"unknown policy: {mode}")
    return quality.route(xp, "exact" if mode == "exact" else "mass_guard", z, g, hot, pen, scale, threshold)


def plan_from_archive(path):
    counts, identity = read_counts(path)
    if identity in {read_counts(p)[1] for p in (stress.COUNTS, stress.SECOND, stress.THIRD)}:
        raise ValueError("duplicate confirmation trace")
    return roster_plan(counts[:stress.PILOT_CHUNKS])


def run(args):
    args.offset = START
    args.stride, args.length = STRIDE, LENGTH
    args.capture = None
    if args.live:
        primary = json.loads((ROOT / "benchmarks/results/verification_quality.json").read_text())
        if quality.digest(quality._read_text(args.arrow).encode()) != primary["text_sha256"]:
            raise ValueError("different corpus")
    if args.extract:
        args.n_spans = FIT_SPANS + TEST_SPANS
        if args.live and (args.counts.exists() or args.mixtures.exists()):
            raise FileExistsError("use new count and mixture paths for a new capture")
        with tempfile.TemporaryDirectory() as tmp:
            args.capture = Path(tmp) / "private"
            quality.run(args, modes=("exact",), extra_files=(
                Path(__file__), Path(placement.__file__), Path(priority.__file__)))
            if args.live:
                placement.extract(args.capture / "keys.npy", args.counts)
                _, digest = read_counts(args.counts)
                priority.encode_confirmation(args.capture, digest, args.mixtures)
        return

    plan, layouts = plan_from_archive(args.counts)
    args.offset += FIT_SPANS * STRIDE
    args.n_spans = TEST_SPANS
    modes = (*BASE, *layouts)
    extra = (Path(__file__), args.counts, stress.COUNTS, stress.PILOT) + tuple(
        Path(m.__file__) for m in (stress, tie_transfer, placement_transfer, paid_guard, subset_guard))
    quality.run(args, modes=modes, selector=route, extra_files=extra, match_plan=plan,
                layouts=layouts, layout_for={name: name for name in layouts},
                limits={name: quality.mass_threshold() for name in modes[1:]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path,
                    default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--counts", type=Path, default=stress.CONFIRMATION)
    ap.add_argument("--mixtures", type=Path, default=priority.CONFIRM)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--extract", action="store_true")
    opt = ap.parse_args()
    if opt.out is None:
        opt.out = PROBE if opt.extract else REPORT
    run(opt)
