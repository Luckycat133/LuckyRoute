#!/usr/bin/env python3
"""Recompute model predictions after independently changing support and coefficients.

Experimental gate only. Training, expert weights and the normal serving
runtime are unchanged. Server-side throughput cannot be inferred here.
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import priced_quality as control, verification_quality as quality
from luckyroute import mixture_projection as proj
from scripts import replay_projection as replay

LAYOUT = {m: "boost" for m in replay.MODES if m.startswith("cache_recover_")}
REPORT = ROOT/"benchmarks/results/projection_quality.json"


def sources():
    return [*control.inputs(), Path(replay.__file__), Path(proj.__file__), Path(__file__), replay.PLAN]


def header(plan, existing):
    return dict(plan=plan, controls=existing, semantics="native keys, restored key order, normalized weights")


def limits(plan):
    caps = {m: plan["fixed"]["parallel"] for m in replay.MODES if m.startswith("parallel_")}
    caps.update({m+"_uniform": policy["cap"] for m, policy in plan["settings"].items()})
    return caps


def route(xp, mode, z, g, hot, pen, scale, threshold, *, plan, existing):
    if mode == "exact" or mode in LAYOUT:
        base = "exact" if mode == "exact" else "cache_recover"
        return control.route(xp, base, z, g, hot, pen, scale, threshold, plan=existing)
    return replay.choose(xp, mode.rsplit("_", 1)[0], z, g, hot, plan)


class ProjectionExperiment(quality.Experiment):
    def gate(self, gate, x, image_mask=None, sequence_start=False):
        if self.mode == "exact" or self.mode.endswith("_gate"):
            # Identical to the unmodified comparison path, including the
            # per-layer native ID and bitwise mixing-coefficient checks.
            return super().gate(gate, x, image_mask, sequence_start)
        mx = self.mx
        cfg, lid = gate._config, self.gates[id(gate)]
        if (x.ndim != 3 or x.shape[:2] != (1, self.length) or cfg.n_activated_experts != replay.K
                or not cfg.norm_topk_prob or cfg.n_routed_experts != replay.source.E or lid in self.rows):
            raise RuntimeError("invalid gate invocation")
        scores, keys = quality._gate_scores(mx, gate, x, image_mask, sequence_start)
        g, z = scores[0], keys[0]
        masks, penalties = self.layouts.get(self.layout, (self.hot, self.pen))
        hot = masks[lid]
        ids = self.selector(mx, self.mode, z, g, hot, penalties[lid], self.scales[lid], self.tau)
        native = quality._order(mx, z, replay.K)
        weights, tv = proj.coefficients(native, g, ids, self.mode.rsplit("_", 1)[1], xp=mx)
        self.checks.append(mx.all(weights >= 0.) & mx.all(mx.abs(mx.sum(weights, -1) - 1.) < 2.e-6))
        used = proj.mg.membership(ids, len(hot), xp=mx)
        union = mx.any(used.reshape(-1, replay.W, len(hot)), axis=1) & ~hot
        self.rows[lid] = (mx.sum(union), mx.sum(~hot[ids]), mx.sum(tv), mx.max(tv))
        return ids[None], weights[None]*cfg.route_scale


def run(args):
    plan = replay.read_plan()
    existing, layout = control.setup()
    args.offset, args.stride, args.length = replay.START, replay.STRIDE, replay.T
    args.n_spans, args.capture = replay.SPANS, None
    selector = partial(route, plan=plan, existing=existing)
    original = quality.Experiment
    try:
        quality.Experiment = ProjectionExperiment
        quality.run(args, modes=replay.MODES, selector=selector, extra_files=sources(),
                    match_plan=header(plan, existing), limits=limits(plan),
                    layouts={"boost": layout}, layout_for=LAYOUT)
    finally:
        quality.Experiment = original


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(quality.DEFAULT_MODEL_DIR)/quality.DEFAULT_MODEL_SPECS[0].name)
    p.add_argument("--arrow", type=Path)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--live", action="store_true")
    run(p.parse_args())
