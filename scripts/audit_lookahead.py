#!/usr/bin/env python3
"""Attribute coverage losses, and compare an exploratory contextual table.

Only a CPU simulation. A threshold on probabilities is optimal for a
single isolated opportunity under a symmetric linear utility with known
probabilities. Prefix constraints, miscalibration and latency may change it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import forecast_table as ft
from luckyroute._safety import atomic_write_text
from scripts import replay_lookahead as replay

exp = replay.exp
SUMMARY = ROOT / "benchmarks/results/lookahead_summary.json"


def contextual(demand, initial, votes, gaps, before, fit):
    free = ~before[:, :, 1:]
    available = (votes > 0) & free
    cold = demand[:, :, 1:] & free
    recent = np.stack([replay.pf.history_scores(span)[0] > 0 for span in demand])
    previous = np.zeros_like(available)
    previous[:, 1:] = votes[:, :-1] > 0
    cells = ft.features(votes, gaps, initial[1:], recent, previous)
    table = ft.fit(cells[:fit], available[:fit], cold[:fit])
    scores = table[np.arange(table.shape[0])[:, None], cells]
    return replay.top(scores, available, cold)


def attribute(base, offered_hits, scores, success, rate, cutoff):
    """Partition one span's misses, counting spill separately at each transition."""
    if (offered_hits.shape != base[:, 1:].shape or offered_hits.dtype.kind not in "iu"
            or (offered_hits < 0).any() or (offered_hits > base[:, 1:]).any()
            or (success.sum(axis=-1) > offered_hits).any()):
        raise ValueError("impossible candidate intersection")
    row = replay.simulate(base, scores, success, rate, cutoff)
    slots = scores.shape[-1]
    possible = np.minimum(base[:, 1:], slots).sum()
    attainable = np.minimum(offered_hits, slots).sum()
    kept = success.sum() if cutoff is None else (success & (scores > cutoff)).sum()
    levels = [row["demand"], base[:, 1:].sum(), possible, attainable, success.sum(),
              kept, row["covered"], 0]
    names = ("no_lead", "capacity", "missing_offer", "rank", "threshold", "credit", "covered")
    split = {k: int(a)-int(b) for k, a, b in zip(names, levels, levels[1:])}
    if min(split.values()) < 0 or sum(split.values()) != row["demand"]:
        raise AssertionError("coverage decomposition failed")
    return {**split, "wasted": row["wasted"]}


def compare(demand, initial, votes, gaps, summary):
    before = np.stack([replay.pf.lfu_residents(x, initial) for x in demand])
    base = (demand & ~before).sum(axis=-1)
    n = int(base[exp.FIT:].sum())
    if n != summary["base_demand"]:
        raise ValueError("inconsistent LFU demand")
    offered = ((votes > 0) & demand[:, :, 1:] & ~before[:, :, 1:]).sum(axis=-1)
    standard = replay.propose(demand, before, votes, gaps)["probability"]
    extra = contextual(demand, initial, votes, gaps, before, exp.FIT)
    out = []
    for b in exp.PLAN["slots"]:
        saved = n - summary["permanent"][str(b)]["hindsight_total"]
        for rate in exp.PLAN["waste_per_hundred"]:
            for name, (v, h) in (("selective", standard), ("context", extra),
                                 ("filtered", extra), ("symmetric", extra)):
                v, h = v[..., :b], h[..., :b]
                cutoff = None
                if name != "context":
                    cutoff = replay.threshold(v[:exp.FIT], h[:exp.FIT], base[:exp.FIT].sum(), rate)
                if name == "symmetric":
                    cutoff = max(.5, cutoff or .0)
                spans = [attribute(base[i], offered[i], v[i], h[i], rate, cutoff)
                         for i in range(exp.FIT, len(base))]
                if name == "selective":
                    check, = (x for x in summary["comparisons"] if x["policy"] == name
                              and x["slots"] == b and x["rate_pct"] == rate)
                    if (cutoff != check["strict_cutoff"] or
                            [[r["covered"], r["wasted"]] for r in spans] !=
                            [r[1:3] for r in check["spans"]]):
                        raise AssertionError("baseline replay mismatch")
                counts = {key: sum(r[key] for r in spans) for key in spans[0]}
                hit, waste = counts["covered"], counts["wasted"]
                out.append(dict(policy=name, slots=b, rate_pct=rate, strict_cutoff=cutoff,
                                totals=counts, demand=n, permanent_saved=saved,
                                gain_if_full_overlap=hit-waste-saved,
                                break_even=(waste+saved)/hit if hit else None,
                                by_span=[[r["covered"], r["wasted"]] for r in spans]))
    return out


def evaluate(report, archive, summary):
    raw = json.loads(report.read_text())
    results = json.loads(summary.read_text())
    initial, demand, votes, gaps = replay.load(raw, archive)
    paths = (report, archive, Path(replay.__file__), Path(replay.pf.__file__),
             Path(replay.hist.block_cache.__file__))
    digest = replay.quality.digest
    if {p.name: digest(p.read_bytes()) for p in paths} != results["sha256"]:
        raise ValueError("stale replay summary")
    return {
        "evidence": "Exploratory CPU simulation on the same teacher-forced captures. "
                    "Unit cost per waste, zero prediction cost in break-even calculation.",
        "table_bytes_per_target": 4 * ft.N_CELLS,
        "by_span_fields": ["covered", "wasted"],
        "policies": {mode: compare(demand[i], initial, votes[i], gaps[i], results["policies"][mode])
                     for i, mode in enumerate(exp.MODES)},
        "sha256": {p.name: digest(p.read_bytes()) for p in (summary, Path(ft.__file__), Path(__file__))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=exp.REPORT)
    parser.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(evaluate(args.report, args.archive, args.summary), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

