#!/usr/bin/env python3
"""Independent comparison against fixed-mask cache routing controls.

Sixteen further spans lie between the original and matched schedules. None
of these targets is used for fitting. Reset logical payment every eight rows.
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import verification_quality as quality, matched_quality
from luckyroute import cache_reference as ref, paid_guard
from scripts import match_verification as fit, calibrate_cache_reference as cache, calibrate_paid as paid


MODES = ("exact", "uniform_match_recover", "max_rank", "cache_prior",
         "mass_guard", "paid", "paid_match")


def route(xp, mode, z, g, hot, pen, scale, threshold, *, plan):
    k, width = quality.K, quality.WIDTH
    if mode in ("exact", "mass_guard", "uniform_match_recover"):
        return matched_quality.route(xp, mode, z, g, hot, pen, scale, threshold, plan=plan)
    if mode == "max_rank":
        return ref.max_rank(z, hot, k, plan["cache"]["max_rank"], xp=xp)
    if mode == "cache_prior":
        return ref.cache_prior(z, hot, k, float(pen[0]) if xp is np else pen[0], xp=xp)
    if mode in ("paid", "paid_match"):
        tau = threshold if mode == "paid" else plan["paid_match"]["tau"]
        return paid_guard.select_paid(z, g, hot, k, tau, width, xp=xp)
    raise ValueError("unknown control")


def comparison():
    plan = dict(fit.read(), cache=cache.read(), paid_match=paid.read())
    if plan["cache"]["target"] != plan["mass_guard"]["union"]:
        raise ValueError("inconsistent matching target")
    hot = quality.masks_and_penalties()[0]
    with np.load(cache.PATH, allow_pickle=False) as data, np.load(fit.ARTIFACT, allow_pickle=False) as pilot:
        if (str(data["source"]) != str(pilot["keys_scores_sha256"])
                or str(data["mask"]) != quality.digest(hot.tobytes())):
            raise ValueError("different pilot or mask")
    boosts = np.array(plan["cache"]["layer_range"]) * plan["cache"]["multiplier"]
    if not np.isfinite(boosts).all() or boosts.shape != (40,) or min(boosts) < 0:
        raise ValueError("invalid layer boosts")
    return plan, (hot, np.broadcast_to(boosts[:, None], hot.shape).astype(np.float32))


def run(args):
    plan, layout = comparison()
    with np.load(fit.ARTIFACT, allow_pickle=False) as data:
        if args.live and quality.digest(quality._read_text(args.arrow).encode()) != str(data["text_sha256"]):
            raise ValueError("corpus mismatch")
    limits = {"paid": plan["mass_guard"]["tau"], "paid_match": plan["paid_match"]["tau"]}
    files = (Path(__file__), fit.ARTIFACT, paid.SWEEP, cache.PATH) + tuple(
        Path(m.__file__) for m in (fit, cache, paid, ref, paid_guard, matched_quality))
    quality.run(args, modes=MODES, selector=partial(route, plan=plan), match_plan=plan,
                layouts={"range_boost": layout}, layout_for={"cache_prior": "range_boost"},
                limits=limits, extra_files=files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path,
                    default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/verification_reference.json")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--capture", type=Path, help="Optional private exact gate capture")
    ap.set_defaults(offset=10240, stride=8192, n_spans=16, length=512)
    run(ap.parse_args())
