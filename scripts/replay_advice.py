#!/usr/bin/env python3
"""Validate advice acceptance on archived native keys with known optima."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import advice_guard as guard, priced_reuse as price, shadow_guard
from luckyroute._safety import atomic_write_text
from scripts import replay_continuation as rep, summarize_continuation as held

K, W = rep.K, rep.W


def check_prefixes(z, hot, fee, result, ratio, width=W):
    """Independently re-evaluate row minima and actual cold unions."""
    for stop in range(1, width+1):
        take = np.arange(len(z)) % width < stop
        decision = price.Decision(*(a[take] for a in result.decision))
        c = price.certificate(z[take], hot, decision, fee, stop)
        if np.any(c["objective"]+result.slack[stop-1::width] > ratio*c["lower"]+1e-9):
            raise ArithmeticError("prefix exceeds its claimed allowance")
    return c


def evaluate(layers, plan, evidence):
    summary = {}
    ratio = float(guard.finite_price.schedule(K, W).ratio)
    for task, fee in rep.SCALES.items():
        oracle = evidence[task]
        exact = float(Fraction(oracle["exact_cost"]))
        rows, protected = {}, {}
        for layer in layers:
            z, hot = rep.audit.prepare(layer, task == "augmented")
            native = rep.mg._top(np, z, K)
            residents = rep.mg._top(np, np.where(hot, z, -np.inf), K)
            # Use only actual archived values in the adversarial control.
            # Unrecorded residents have sentinel keys and must never be picked.
            pool = rep.mg.membership(native, len(hot)) | rep.mg.membership(residents, len(hot))
            offers = {"minimum": None, "native": native, "residents": residents,
                      "weakest_shortlist": rep.mg._top(np, np.where(pool, -z, -np.inf), K)}
            for name in ("value", "occurrence"):
                table = np.array(plan["tables"][task][name], dtype=np.float64)
                offers[name] = rep.cp.route(z, hot, K, fee, W, table).ids
            backup = guard.route(z, hot, K, fee, W)
            for name, ids in offers.items():
                result = backup if ids is None else guard.route(z, hot, K, fee, W, ids)
                cert = check_prefixes(z, hot, fee, result, ratio)
                item = rows.setdefault(name, dict(tested=0, accepted=0, cost=0., lower=0.,
                                                  loads=0, unguarded=0.))
                item["cost"] += float(cert["objective"].sum())
                item["lower"] += float(cert["lower"].sum())
                item["loads"] += int(cert["loads"].sum())
                if ids is not None:
                    item["tested"] += len(z)
                    item["accepted"] += int(result.accepted.sum())
                    raw = price.Decision(ids, result.decision.native, np.zeros_like(ids, dtype=float))
                    item["unguarded"] += float(price.certificate(z, hot, raw, fee, W)["objective"].sum())
                    if name not in ("value", "occurrence", "weakest_shortlist"):
                        continue
                    for cap, repair in ((1., True), (1.05, False), (1.05, True), (1.25, True)):
                        proj = shadow_guard.route(z, hot, K, fee, W, backup.decision.ids, ids,
                                                  ratio=cap, repair=repair, extra_budget=backup.slack)
                        if np.any(proj.objective+proj.liability > proj.reference+backup.slack+1e-9):
                            raise ArithmeticError("spent the reference's reserve")
                        info = protected.setdefault(f"{name}_{cap}_{int(repair)}", dict(
                            proposal=name, multiplier=cap, repair=repair, cost=0., loads=0,
                            retained=0, rows=0, intact=0))
                        data = price.Decision(proj.ids, raw.native, raw.charge)
                        check = price.certificate(z, hot, data, fee, W)
                        if np.any(np.abs(check["objective"]-proj.objective[W-1::W]) > 1e-9):
                            raise ArithmeticError("inconsistent projected cost")
                        info["cost"] += float(check["objective"].sum())
                        info["loads"] += int(check["loads"].sum())
                        info["retained"] += int(proj.retained.sum())
                        info["rows"] += len(z)
                        info["intact"] += int((proj.retained == K).sum())
        for s in protected.values():
            s["ratio"] = s["cost"]/exact
            s["retained_fraction"] = s["retained"]/(K*s["rows"])
            if not exact-1e-8 <= s["cost"] <= s["multiplier"]*rows["minimum"]["cost"]+1e-8:
                raise ArithmeticError("invalid projected cost ratio")
        for name, s in rows.items():
            if s["lower"] > exact+1.e-8 or s["cost"] < exact-1.e-8:
                raise ArithmeticError("offline cost inconsistent")
            s["ratio"] = s["cost"]/exact
            if name in oracle["policies"] and abs(oracle["policies"][name]["cost"]-s["unguarded"]) > 1e-8:
                raise ArithmeticError("policy replay changed")
            if s["tested"]:
                s["unguarded_ratio"] = s["unguarded"]/exact
            else:
                del s["unguarded"]
        summary[task] = dict(competitive=ratio, offline=oracle["exact_cost"],
                             blocks=oracle["search"]["blocks"], policies=rows, shadow=protected)
    return summary


def replay(*, development_only=False):
    plan = rep.read_plan()
    pilot = rep.trial.read(rep.trial.ARTIFACT)
    dev = [(z[rep.LENGTH:], g[rep.LENGTH:], h) for z, g, h in pilot]
    results = ROOT/"benchmarks/results"
    ref = json.loads((results/"continuation_replay.json").read_text())
    record = {"scope": "CPU fixed keys, each fee held constant. Each proposal source keeps "
                       "its own purchase history. Checks include all prefixes. The shadow uses both "
                       "limits. No model outputs or timing.",
              "fee": rep.SCALES, "development": evaluate(dev, plan, ref["evidence"])}
    if not development_only:
        report = json.loads(held.exp.REPORT.read_text())
        captured = held.samples(report, held.exp.ARCHIVE, held.quality.masks_and_penalties()[0])
        control = json.loads((results/"continuation_summary.json").read_text())
        record["confirmation"] = evaluate(captured, plan, control["cpu_fixed_inputs"]["evidence"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(replay(development_only=args.development_only), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

