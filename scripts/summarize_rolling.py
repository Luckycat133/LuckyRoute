#!/usr/bin/env python3
"""Paired vocabulary effects and separate fixed-capacity replay of rolling recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import rolling_quality as exp, rounding_quality as rounding, suffix_quality as suffix
from luckyroute import block_cache
from luckyroute._safety import atomic_write_text
from scripts import replay_projection as projection, summarize_quality as stats, summarize_transfer_quality as transfer

PAIRS = (exp.PRIMARY,
         *((p+"_"+a, p+"_"+b) for p in ("uniform", "tv") for a, b in (
             ("group", "first"), ("seven", "group"), ("capacity", "seven"), ("all", "capacity"))),
         ("tv_capacity", "tv_group"))


def disjoint():
    intervals = [(x.START+i*x.STRIDE, length) for x, length in (
        (rounding, rounding.T), (projection, projection.T), (suffix, 2*suffix.LENGTH-1))
        for i in range(x.SPANS)]
    for start in range(exp.START, exp.START+exp.SPANS*exp.STRIDE, exp.STRIDE):
        if start <= 15360+15*8192+512 or any(
                start <= s+n and start+exp.T >= s for s, n in intervals):
            raise ValueError("overlapping WikiText positions")
        intervals.append((start, exp.T))


def physical(need, initial, expected):
    cold = int((need & ~initial).sum())
    if cold != expected:
        raise ValueError("recorded and archived cold counts differ")
    values = block_cache.replay(need, initial)
    if any(np.any(values[k].sum(0) < values["offline"].sum(0)) for k in ("lru", "lfu")):
        raise ValueError("offline minimum exceeds attainable replay")
    return dict(demands=int(need.sum()), initial=cold,
                **{k: int(v.sum()) for k, v in values.items()})


def paired(rows, a, b):
    draws = np.random.default_rng(stats.BOOT_SEED).integers(0, len(rows), (stats.BOOT_REPS, len(rows)))
    out = {}
    for rule in ("demands", "initial", "lru", "lfu", "offline"):
        x, y = (np.array([r[m][rule] for r in rows]) for m in (a, b))
        if (y <= 0).any():
            raise ValueError("undefined load ratio")
        boot = x[draws].sum(1)/y[draws].sum(1)
        out[rule] = dict(ratio=float(x.sum()/y.sum()), ci95=np.percentile(boot, [2.5, 97.5]).tolist())
    return out


def summarize(report, archive):
    disjoint()
    cfg = exp.read_plan()
    mask = exp.quality.masks_and_penalties()[0]
    transfer._fingerprints(report, json.loads(transfer.PRIMARY.read_text()), exp.sources())
    hashes = report["span_sha256_le_i64"]
    if (report["fixed_key_matching"] != cfg or any(k in report for k in ("layout_for", "extra_masks_sha256_u8"))
            or len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS
            or any(not re.fullmatch(r"[a-f0-9]{64}", s) for s in hashes)):
        raise ValueError("different settings or span hashes")
    rows, length = stats.validate_report(report, exp.MODES, exp.START, exp.STRIDE,
                                        cfg["threshold"], cfg["mask_sha256"], int(mask.sum()),
                                        n_spans=exp.SPANS)
    if any(r[m]["max_gate_tv"] > cfg["threshold"]+2.e-6 for r in rows for m in exp.MODES if m.startswith("tv_")):
        raise ValueError("exceeded the declared mixture cap")
    with np.load(archive, allow_pickle=False) as saved:
        if (str(saved["plan"]) != exp.FROZEN or saved["modes"].tolist() != list(exp.MODES)
                or saved["spans"].tolist() != hashes):
            raise ValueError("archive differs from the model report")
        demand = exp.history.unpack(saved["demand"], len(exp.MODES), exp.SPANS)
    replay = [{m: physical(demand[i, j], mask, row[m]["cold_union"])
               for i, m in enumerate(exp.MODES)} for j, row in enumerate(rows)]
    totals = {m: {k: sum(r[m][k] for r in replay) for k in replay[0][m]} for m in exp.MODES}
    pairs = {a+"_vs_"+b: dict(stats.paired_bootstrap(rows, a, b), simulated=paired(replay, a, b))
             for a, b in PAIRS}
    return dict(evidence=report["evidence"], plan=exp.FROZEN, grid=cfg, positions=length*len(rows),
                native_checks=report["native_consistency_checks"], bootstrap=report["bootstrap"],
                metrics=report["summary"], comparisons=pairs, replacement=totals, per_span=replay,
                caveat="CPU cache simulation on actual layer demands, no prefill or rejected rows. "
                       "Reset at each span. Initial placement free. Offline has future access.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=exp.REPORT)
    p.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    body = json.dumps(summarize(json.loads(args.input.read_text()), args.archive), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, body)
    else:
        print(body, end="")
