#!/usr/bin/env python3
"""Pilot calibration and independent fixed-input checks for coefficient projection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import mixture_projection as proj
from luckyroute._safety import atomic_write_text
from scripts import replay_priced as source

K, T, W = source.K, source.LENGTH, source.WIDTH
PLAN = ROOT/"artifacts/projection_plan.json"
START, STRIDE, SPANS = 148736, 8192, 16
FEES = ("tight", "bounded", "free")
BASES = ("parallel", "uniform_recover", *FEES)
MODES = ("exact", *(f"{base}_{rule}" for base in ("parallel", "cache_recover", *BASES[1:])
                    for rule in (proj.RULES if base in ("parallel", "cache_recover") else proj.RULES[:2])))
PRIMARY = ("bounded_uniform", "bounded_gate")
FROZEN = "bf844aa7fb915f332dbcf8e79123c11decd59d83ae47ef9c46319a5a009083da"


def matched(values, target):
    """Choose an interior fee, or go past the last finite fee if infeasible."""
    if (type(target) is not int or target < 0 or values.ndim != 1
            or not np.all(values > 0)):
        raise ValueError("expected a load target and positive critical fees")
    forced = int(np.isinf(values).sum())
    changes, counts = np.unique(values[np.isfinite(values)], return_counts=True)
    demand = len(values) - np.r_[0, counts.cumsum()]
    i = int(np.argmin(np.abs(demand-target)))
    # Probabilities in [0,1] bound every possible increment by two.
    lo = float(changes[i-1]) if i else 0.
    hi = float(changes[i]) if i < len(changes) else 3.
    fee = float(np.float32((hi+lo)/2))
    if not lo <= fee < hi:
        fee = lo
    return dict(fee=fee, forced=forced, predicted=int(demand[i]))


def make_plan(layers):
    old = json.loads(source.REPORT.read_text())["calibration"]
    fixed = {m: old["prices"][m] for m in BASES[:2]}
    caps = dict(tight=fixed["parallel"], bounded=0.30, free=1.)
    settings = {}
    for name, cap in caps.items():
        critical = np.concatenate([proj.critical_fees(z[:T], g[:T], hot, K, W, cap)
                                   for z, g, hot in layers])
        settings[name] = dict(cap=cap, **matched(critical, old["target"]))
    return dict(start=START, stride=STRIDE, spans=SPANS, length=T, modes=list(MODES),
                primary_pair=list(PRIMARY), primary_metric="relative perplexity", target=old["target"],
                fixed=fixed, settings=settings)


def read_plan(path=PLAN, layers=None):
    data = path.read_bytes()
    if source.quality.digest(data) != FROZEN:
        raise ValueError("unexpected coefficient plan")
    plan = json.loads(data)
    actual = make_plan(source.read(source.ARTIFACT) if layers is None else layers)
    if plan != actual:
        raise ValueError("pilot or projection settings changed")
    return plan


def choose(xp, base, z, g, hot, plan):
    if base in FEES:
        control = plan["settings"][base]
        return proj.select(z, g, hot, K, control["fee"], W, control["cap"], xp=xp)
    return source.decide(xp, base, z, g, hot, plan["fixed"]).ids


def evaluate(layers, plan, start):
    """Sum coefficient discrepancies on fixed actual rows, independent dense arithmetic."""
    rows = {}
    n = T*len(layers)
    for z, g, hot in layers:
        z, g = z[start:start+T], g[start:start+T]
        native = source.mg._top(np, z, K)
        p = np.where(source.mg.membership(native, len(hot)), g, 0.).astype(float)
        p /= p.sum(1, keepdims=True)
        for base in BASES:
            route = choose(np, base, z, g, hot, plan)
            count = source.union(route, hot)
            if base in FEES:
                setting = plan["settings"][base]
                critical = proj.critical_fees(z, g, hot, K, W, setting["cap"])
                if count != np.sum(critical > setting["fee"]):
                    raise AssertionError("critical count differs")
            for rule in proj.RULES[:2]:
                key = base+"_"+rule
                out, tv = proj.coefficients(native, g, route, rule)
                q = np.zeros_like(p)
                np.put_along_axis(q, route, out, -1)
                diff = q-p
                actual = .5*np.abs(diff).sum(1)
                loss = (diff**2).sum(1)
                if not np.allclose(actual, tv, atol=3.e-7, rtol=0.):
                    raise AssertionError("inconsistent probability discrepancy")
                if rule == "gate":
                    standard = q, actual, loss
                else:
                    old, old_tv, old_loss = standard
                    if (np.any(old_tv+3.e-7 < actual)
                            or not np.allclose(old_loss-loss, ((q-old)**2).sum(1), atol=3.e-7, rtol=0.)):
                        raise AssertionError("projection identity failed")
                    if base in FEES and actual.max() > setting["cap"]+3.e-7:
                        raise AssertionError("TV exceeds ceiling")
                item = rows.setdefault(key, dict(requests=0, tv=0., squared=0., peak=0.))
                item["requests"] += count
                item["tv"] += float(actual.sum())/n
                item["peak"] = max(item["peak"], float(actual.max()))
                item["squared"] += float(loss.sum())/n
    for key, record in rows.items():
        for metric in ("tv", "peak", "squared"):
            record[metric] = round(record[metric], 8)
    return rows


def run():
    layers = source.read(source.ARTIFACT)
    plan = read_plan(layers=layers)
    pilot = evaluate(layers, plan, 0)
    if (pilot["parallel_gate"]["requests"] != plan["target"]
            or any(pilot[m+"_uniform"]["requests"] != plan["settings"][m]["predicted"] for m in FEES)):
        raise ValueError("changed pilot union")
    return dict(evidence="CPU replay on two fixed passages. Logical requests and coefficient errors.",
                layer_rows_per_passage=T*len(layers), settings=plan["settings"],
                pilot=pilot, second=evaluate(layers, plan, T))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.freeze:
        with PLAN.open("x") as f:
            json.dump(make_plan(source.read(source.ARTIFACT)), f, indent=2, allow_nan=False)
            f.write("\n")
        print(source.quality.digest(PLAN.read_bytes()))
    else:
        raw = json.dumps(run(), indent=2, allow_nan=False)+"\n"
        if args.out:
            atomic_write_text(args.out, raw)
        else:
            print(raw, end="")
