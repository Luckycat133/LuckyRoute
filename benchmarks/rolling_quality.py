#!/usr/bin/env python3
"""Compare grouped and renewed eligibility on a separate token schedule.

All gates see the same fixed logical mask for a layer. Archive the actual
unordered demands for a separate cache simulation. No server timing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as quality
from luckyroute import mass_guard as mg, rolling_reuse as rolling, uniform_reuse
from scripts import replay_history as history

START, STRIDE, SPANS, T = 149760, 8192, 16, 512
W, K, L, E = quality.WIDTH, quality.K, 40, 384
RULES = ("first", "group", "seven", "capacity", "all")
MODES = ("exact", *(f"{policy}_{rule}" for policy in ("uniform", "tv") for rule in RULES))
PRIMARY = ("uniform_capacity", "uniform_group")
REPORT = ROOT/"benchmarks/results/rolling_quality.json"
ARCHIVE = ROOT/"artifacts/rolling_demand.npz"
PLAN = ROOT/"artifacts/rolling_plan.json"
FROZEN = "430b8dcfca736d1632b1e14a0d6c78adc169c4949fe63a62e84dc5b42eff30cf"


def sources():
    return [Path(__file__), Path(history.__file__), Path(rolling.__file__),
            Path(uniform_reuse.__file__), PLAN]


def plan():
    hot = quality.masks_and_penalties()[0]
    h = hot.sum(1)//K-W
    if hot.shape != (L, E) or h.min() < W-1 or len(np.unique(hot, axis=0)) != L:
        raise ValueError("need distinct layer masks with room for protected history")
    return dict(start=START, stride=STRIDE, spans=SPANS, length=T, width=W, choices=K,
                modes=list(MODES), horizons=h.tolist(), mask_sha256=quality.digest(hot.tobytes()),
                penalty=quality.UNIFORM_DELTA, threshold=quality.mass_threshold(),
                primary_pair=list(PRIMARY), primary_metric="paired relative perplexity change",
                secondary="Replacement loads on each trajectory. Initial mask reset before each span.")


def read_plan(path=PLAN):
    raw = path.read_bytes()
    result = plan()
    if quality.digest(raw) != FROZEN or json.loads(raw) != result:
        raise ValueError("rolling schedule or policy mismatch")
    return result


def choose(xp, mode, z, g, hot, tau, horizon):
    native = quality._order(xp, z, K)
    if mode == "exact":
        return native
    if mode not in MODES:
        raise ValueError("unknown recovery rule")
    family, rule = mode.split("_")
    width = W if rule == "group" else 1
    if family == "uniform":
        first = uniform_reuse.select_uniform(z, hot, K, quality.UNIFORM_DELTA, width, xp=xp)
    else:
        curve = mg.frontier(z, g, hot, K, xp=xp)
        first = mg.select(z, curve, tau, width, xp=xp)
    if rule in ("first", "group"):
        return first
    h = {"seven": W-1, "capacity": horizon, "all": T}[rule]
    return rolling.scan(z, native, first, h, xp=xp)


class Collector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.hot = quality.masks_and_penalties()[0]
        self.pending = []
        self.saved = {mode: [] for mode in MODES}
        self.completed = 0

    def flush(self):
        if not self.pending:
            return
        if len(self.pending) != L:
            raise RuntimeError("incomplete layer sequence")
        xp = self.xp
        needs, checks = (xp.stack(col) for col in zip(*self.pending))
        if xp is not np:
            xp.eval(needs, checks)
        if not np.asarray(checks).all():
            raise RuntimeError("different layer order or mask")
        self.saved[self.mode].append(np.array(needs).transpose(1, 0, 2))
        self.pending.clear()
        self.completed += 1

    def __call__(self, xp, mode, z, g, hot, pen, scale, threshold):
        if len(self.pending) == L:
            self.flush()
        if not self.pending:
            self.xp, self.mode = xp, mode
        if mode != self.mode or mode != MODES[self.completed % len(MODES)] or z.shape != (T, E):
            raise RuntimeError("different policy or gate geometry")
        layer = len(self.pending)
        ids = choose(xp, mode, z, g, hot, threshold, self.cfg["horizons"][layer])
        demand = xp.any(mg.membership(ids, E, xp=xp).reshape(-1, W, E), axis=1)
        self.pending.append((demand, xp.all(hot == xp.array(self.hot[layer]))))
        return ids

    def finish(self, path, report):
        self.flush()
        if self.completed != SPANS*len(MODES) or any(len(x) != SPANS for x in self.saved.values()):
            raise RuntimeError("incomplete policy or span coverage")
        data = history.pack([np.stack(values) for values in self.saved.values()])
        with path.open("xb") as f:
            np.savez_compressed(f, demand=data, modes=np.asarray(MODES), plan=np.asarray(FROZEN),
                                spans=np.asarray(report["span_sha256_le_i64"]))


def run(args):
    cfg = read_plan()
    if args.live and (args.archive.exists() or args.out.exists()):
        raise FileExistsError("choose fresh archive and report paths")
    args.offset, args.stride, args.n_spans, args.length = START, STRIDE, SPANS, T
    args.capture = None
    observer = Collector(cfg)
    quality.run(args, modes=MODES, selector=observer, extra_files=sources(), match_plan=cfg,
                limits={m: cfg["threshold"] for m in MODES if m.startswith("tv_")})
    if args.live:
        observer.finish(args.archive, json.loads(args.out.read_text()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(quality.DEFAULT_MODEL_DIR)/quality.DEFAULT_MODEL_SPECS[0].name)
    p.add_argument("--arrow", type=Path)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--live", action="store_true")
    run(p.parse_args())
