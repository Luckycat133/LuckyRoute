#!/usr/bin/env python3
"""Teacher forcing with causal purchases and additive-cost advice.

GPU forwards, fixed simulated roster, NumPy reference decisions on the
experimental branches. These synchronizations rule out timing conclusions.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import priced_quality as control, verification_quality as quality
from luckyroute import mass_advice as learner, mass_rounding as lottery
from scripts import replay_mass_rounding as replay

W, K, E = replay.W, replay.K, replay.E
L, T = replay.source.LAYERS, replay.source.LENGTH
START, STRIDE, SPANS = 147968, 8192, 16
SEEDS = (12289, 24593, 49157)
PLAN = ROOT / "artifacts/rounding_plan.json"
FROZEN = "dc06e584aec0cf9c7e70900d9f70c3a4f452765d9e1b4b122e86f7b5c2a5c32f"
REPORT = ROOT / "benchmarks/results/rounding_quality.json"
CONTROL = ("exact", "parallel", "cache_recover", "single_mass", "mass", "square")
LAYOUT = {"cache_recover": "boost"}
FIXED = {"deterministic": (1, "deterministic"), "learned": (1, "proposal"),
         "learned_square": (2, "proposal")}
RANDOM = {"protected": (1, True), "independent": (1, False), "protected_square": (2, True)}
MODES = (*CONTROL, *FIXED, *(f"{m}_{i}" for m in RANDOM for i in range(len(SEEDS))))


def sources(plan):
    return [Path(__file__), *control.inputs(), plan,
            *(Path(m.__file__) for m in (replay, lottery, lottery.finite_price, learner))]


def make_plan():
    source = replay.source
    pilot = source.read(source.ARTIFACT)
    raw = replay.pack([(z[:T], g[:T], h) for z, g, h in pilot])
    controls, _ = control.setup()
    info = dict(start=START, stride=STRIDE, length=T, spans=SPANS, modes=list(MODES),
                seeds=list(SEEDS), target=controls["target"], objectives={})
    for power, name in ((1, "mass"), (2, "square")):
        fixed = controls["prices"][name]
        table = learner.fit(raw[0], raw[1]**power, E, fixed)
        codes = learner.features(raw[0], raw[1]**power, E, fixed)
        fit = replay.match((*raw, table[codes]), power, info["target"])
        info["objectives"][name] = dict(scale=fixed, table=table.tolist(),
                                        fee={m: value["fee"] for m, value in fit.items()},
                                        expected={m: value["expected_loads"] for m, value in fit.items()})
    return info


def header(plan, controls):
    return {**{k: v for k, v in plan.items() if k != "objectives"},
            "objectives": {key: {k: v for k, v in values.items() if k != "table"}
                           for key, values in plan["objectives"].items()},
            "controls": controls, "selection": "NumPy for learned and deterministic offers"}


def decide(mode, z, g, hot, plan, span, layer):
    if z.shape != (T, E) or not 0 <= span < SPANS or not 0 <= layer < L:
        raise ValueError("invalid gate or span index")
    if mode in FIXED:
        power, method = FIXED[mode]
        balanced = False
        u = np.zeros((T//W, W, K))
    else:
        label, i = mode.rsplit("_", 1)
        if mode not in MODES or label not in RANDOM:
            raise ValueError("unrecognized draw")
        power, balanced = RANDOM[label]
        method = "project"
        # Use the same underlying draws for the two protected objectives.
        # Systematic draws take the first of the k independent uniforms.
        u = np.random.Generator(np.random.PCG64([SEEDS[int(i)], span, layer])).random((T//W, W, K))
        if balanced:
            u = u[..., 0]
    cfg = plan["objectives"]["mass" if power == 1 else "square"]
    fee = cfg["fee"]["protected" if method == "project" else method]
    advice = None
    if method != "deterministic":
        ids = replay.source.mg._top(np, z, K)
        raw = np.take_along_axis(g, ids, -1).astype(float)
        mass = (raw/raw.sum(1, keepdims=True)).reshape(-1, W, K)
        native = ids.reshape(mass.shape)
        offers = np.where(hot[native], 0., mass**power)
        code = learner.features(native, offers, E, cfg["scale"])
        advice = learner.recommend(offers, np.asarray(cfg["table"])[code], fee)
    return lottery.route(z, g, hot, K, fee, W, u, power=power, balanced=balanced,
                         mode=method, advice=advice)


class Selector:
    def __init__(self, plan, controls):
        self.plan, self.controls = plan, controls
        self.calls = 0
        self.masks = quality.masks_and_penalties()[0]

    def __call__(self, xp, mode, z, g, hot, pen, scale, threshold):
        forward, layer = divmod(self.calls, L)
        span, position = divmod(forward, len(MODES))
        if MODES[position] != mode or span >= SPANS:
            raise RuntimeError("changed evaluation order")
        self.calls += 1
        if mode in CONTROL:
            return control.route(xp, mode, z, g, hot, pen, scale, threshold, plan=self.controls)
        if not np.array_equal(np.asarray(hot), self.masks[layer]):
            raise RuntimeError("unexpected layer or resident IDs")
        picked = decide(mode, np.asarray(z), np.asarray(g), self.masks[layer], self.plan, span, layer)
        return xp.array(picked, dtype=xp.int32)


def read_plan(path, recomputed=None):
    raw = path.read_bytes()
    if quality.digest(raw) != FROZEN:
        raise ValueError("changed frozen rounding plan")
    plan = json.loads(raw)
    computed = make_plan() if recomputed is None else copy.deepcopy(recomputed)
    for key, saved in plan["objectives"].items():
        # CPU and serving NumPy builds can differ by a final reduction bit.
        # The actual tables, fees, seeds, order and schedules must match exactly.
        actual = computed["objectives"][key]["expected"]
        if (set(actual) != set(saved["expected"]) or any(
                not abs(value-saved["expected"][k]) < 1.e-8 for k, value in actual.items())):
            raise ValueError("changed pilot demand")
        computed["objectives"][key]["expected"] = saved["expected"]
    if computed != plan:
        raise ValueError("changed pilot or policy plan")
    return plan


def run(args):
    computed = make_plan()
    if args.freeze:
        if PLAN.is_file():
            computed = read_plan(PLAN, computed)
        with args.plan.open("x") as out:
            json.dump(computed, out, indent=2, allow_nan=False)
            out.write("\n")
    plan = read_plan(args.plan, computed)
    controls, layout = control.setup()
    args.offset, args.stride, args.length, args.n_spans = START, STRIDE, T, SPANS
    args.capture = None
    selector = Selector(plan, controls)
    quality.run(args, modes=MODES, selector=selector, extra_files=sources(args.plan),
                match_plan=header(plan, controls), limits={"parallel": quality.mass_threshold()},
                layouts={"boost": layout}, layout_for=LAYOUT)
    if args.live and selector.calls != L*len(MODES)*SPANS:
        raise RuntimeError("missing observations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(quality.DEFAULT_MODEL_DIR)/quality.DEFAULT_MODEL_SPECS[0].name)
    p.add_argument("--arrow", type=Path)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--plan", type=Path, default=PLAN)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--live", action="store_true")
    actions.add_argument("--freeze", action="store_true")
    run(p.parse_args())
