#!/usr/bin/env python3
"""Independent teacher-forced evaluation of prices calibrated by fixed-key replay.

The Cache-Prior and uniform recovery pairs keep the first pass identical.
There is no timing interpretation of the simulated request counters.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import reference_quality as ref, verification_quality as quality
from luckyroute import mass_guard as mg
from scripts import replay_priced as replay

REPORT = ROOT / "benchmarks/results/priced_quality.json"
MODES = ("exact", "strong_adjusted", "strong_ordered", "strong_recover",
         "uniform", "cache_prior", "cache_recover", *replay.MODES[1:])
START, STRIDE, SPANS = 13312, 8192, 16
LAYOUT = {"cache_prior": "boost", "cache_recover": "boost"}


def inputs():
    return (Path(__file__), replay.ARTIFACT, replay.REPORT, replay.COUNTS,
            ref.fit.ARTIFACT, ref.cache.PATH, ref.paid.SWEEP,
            *(Path(m.__file__) for m in (ref, ref.ref, ref.fit, ref.cache, ref.paid, replay,
                                          replay.price, replay.uniform_reuse)))


def setup():
    report = json.loads(replay.REPORT.read_text())
    plan = report["calibration"]
    if (report["layers"] != replay.LAYERS or report["positions_per_split"] != replay.LENGTH
            or set(plan["prices"]) != set(replay.MODES[1:])
            or any(report["pilot"][m]["loads"] != n for m, n in plan["predicted"].items())
            or plan["prices"]["parallel"] != quality.mass_threshold()):
        raise ValueError("invalid price calibration")
    cache, layout = ref.comparison()
    if cache["cache"]["J"] != 1:
        raise ValueError("expected one protected rank")
    return dict(prices=plan["prices"], target=plan["target"], cache=cache["cache"]), layout


def route(xp, mode, z, g, hot, pen, scale, threshold, *, plan):
    k, width = quality.K, quality.WIDTH
    if mode in ("strong_adjusted", "strong_ordered"):
        first = quality.route(xp, "uniform", z, g, hot, pen, scale, threshold)
        return first if mode == "strong_adjusted" else replay.price._ordered(z, first, xp)
    if mode == "strong_recover":
        return replay.uniform_reuse.select_uniform(z, hot, k, quality.UNIFORM_DELTA, width, xp=xp)
    if mode == "uniform":
        # Match the recovery arm's mixing reduction order whenever IDs agree.
        first = mg._top(xp, z - plan["prices"]["uniform_recover"]*(~hot).astype(z.dtype), k)
        return replay.price._ordered(z, first, xp)
    if mode in LAYOUT:
        first = ref.route(xp, "cache_prior", z, g, hot, pen, scale, threshold, plan=plan)
        if mode == "cache_prior":
            return first
        original = mg.membership(mg._top(xp, z, k), z.shape[1], xp=xp)
        visible = mg.visible_prefix(first, z.shape[1], width, xp=xp)
        eligible = mg.membership(first, z.shape[1], xp=xp) | (original & visible)
        return mg._top(xp, xp.where(eligible, z, -float("inf")), k)
    return replay.decide(xp, mode, z, g, hot, plan["prices"]).ids


def run(args):
    plan, layout = setup()
    if args.live and replay.evaluate() != json.loads(replay.REPORT.read_text()):
        raise ValueError("fixed-key replay changed")
    args.offset, args.length, args.n_spans = START, replay.LENGTH, SPANS
    args.stride, args.capture = STRIDE, None
    quality.run(args, modes=MODES, selector=partial(route, plan=plan), match_plan=plan,
                layouts={"boost": layout}, layout_for=LAYOUT, extra_files=inputs(),
                limits={"parallel": plan["prices"]["parallel"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path,
                    default=Path(quality.DEFAULT_MODEL_DIR)/quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument("--live", action="store_true")
    run(ap.parse_args())
