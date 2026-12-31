#!/usr/bin/env python3
"""Teacher-forced comparison with two controls calibrated on independent keys.

The new targets start halfway between consecutive primary spans. Equal union
on the calibration trace is not a claim about realized load on these targets.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import verification_quality as quality
from luckyroute import mass_guard, placement_transfer
from scripts import replay_verification as replay
from scripts import match_verification as calibration


LOCAL_MODES = {
    "token_uniform": "token", "token_mass_guard": "token",
    "block_uniform": "block", "block_uniform_recover": "block",
    "block_single": "block", "block_prefix": "block", "block_mass_guard": "block",
}
MODES = ("exact", "uniform", "uniform_recover", "mass_match",
         "uniform_match", "uniform_match_recover", "mass_guard", *LOCAL_MODES)


def route(xp, mode, z, g, hot, pen, scale, threshold, *, plan):
    if mode in LOCAL_MODES:
        mode = mode.split("_", 1)[1]
    if mode in quality.MODES:
        return quality.route(xp, mode, z, g, hot, pen, scale, threshold)
    if mode == "mass_match":
        return quality.route(xp, "mass_guard", z, g, hot, pen, scale, plan[mode]["tau"])
    if mode not in MODES:
        raise ValueError("unknown comparison policy")
    delta = plan[mode.removesuffix("_recover")]["delta"]
    first = quality._order(xp, z - delta * (~hot).astype(xp.float32), quality.K)
    if mode == "uniform_match":
        return first
    # Let paid *exact* experts replace only non-exact substitutions. This is
    # the same recovery used by the TV policy, with a uniform first pass.
    experts = z.shape[1]
    exact = quality._order(xp, z, quality.K)
    visible = mass_guard.visible_prefix(first, experts, quality.WIDTH, xp=xp)
    chosen = mass_guard.membership(first, experts, xp=xp)
    candidates = chosen | (visible & mass_guard.membership(exact, experts, xp=xp))
    return quality._order(xp, xp.where(candidates, z, -float("inf")), quality.K)


def local_layouts():
    """Re-rank experts within each layer using the same 2,048 fixed pilot rows."""
    cfg = json.loads(quality.PROFILE.read_text())["profiles"]["prefix"]
    emb = replay.load_expert_embeddings_numpy(quality.HEAD)
    layouts = {}
    with np.load(calibration.ARTIFACT, allow_pickle=False) as data:
        for name in ("token", "block"):
            counts = data["local_" + name + "s"]
            hot = placement_transfer.rank_mask(counts, cfg["caps_050"])
            red = np.stack([replay.compute_dynamic_redundancy(u, h) for u, h in zip(emb, hot)])
            a = cfg["redundancy_alpha"]
            pen = np.asarray(cfg["deltas"], dtype=np.float32)[:, None] * (1 - a + a * red) * ~hot
            layouts[name] = (hot, pen.astype(np.float32))
    return layouts


def run(args):
    plan = calibration.read()
    masks = quality.masks_and_penalties()[0]
    if plan["uniform"]["delta"] != quality.UNIFORM_DELTA or plan["mass_guard"]["tau"] != quality.mass_threshold():
        raise ValueError("expected unchanged original controls")
    if (args.offset, args.stride, args.n_spans, args.length) != (12288, 8192, 16, 512):
        raise ValueError("invalid comparison schedule")
    with np.load(calibration.ARTIFACT, allow_pickle=False) as data:
        if str(data["mask_sha256_u8"]) != quality.digest(masks.tobytes()):
            raise ValueError("resident mask differs from matching run")
        if args.live and quality.digest(quality._read_text(args.arrow).encode()) != str(data["text_sha256"]):
            raise ValueError("corpus differs from matching run")
    limits = {m: plan["mass_guard"]["tau"] for m in MODES if m.endswith("mass_guard")}
    limits["mass_match"] = plan["mass_match"]["tau"]
    quality.run(args, modes=MODES, selector=partial(route, plan=plan), match_plan=plan,
                layouts=local_layouts(), layout_for=LOCAL_MODES, limits=limits,
                extra_files=(Path(__file__), Path(calibration.__file__), calibration.ARTIFACT,
                             Path(placement_transfer.__file__), Path(replay.compute_dynamic_redundancy.__code__.co_filename)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path,
                    default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--arrow", type=Path, help="Cached WikiText-2 raw test Arrow file")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/verification_matched.json")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--capture", type=Path, help="Private directory for optional exact gate replay")
    ap.set_defaults(offset=12288, stride=8192, n_spans=16, length=512)
    run(ap.parse_args())

