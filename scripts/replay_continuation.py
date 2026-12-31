#!/usr/bin/env python3
"""Fit suffix credits on the original pilot and calibrate cold-load counts.

All optimizer comparisons are fixed-key CPU simulations. The model-forward
experiment has a disjoint schedule and reuses the frozen lookup tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import continuation_price as cp, finite_price as finite, mass_guard as mg
from luckyroute._safety import atomic_write_text
from scripts import audit_priced_optimum as audit, replay_priced as trial

PLAN = ROOT / "artifacts/continuation_plan.json"
OPTIMUM = ROOT / "benchmarks/results/priced_optimum.json"
K, W, LENGTH = trial.K, trial.WIDTH, trial.LENGTH
SCALES = {"key": audit.KEY_FEE, "augmented": audit.MIX_FEE}
BASE = ("exact", "parallel", "uniform_recover", "purchases", "residual", "mixture")
LEARNED = ("position", "occurrence", "value", "clipped",
           "aug_occurrence", "aug_value", "aug_clipped")
MODES = (*BASE, "half", *LEARNED)


def policy(mode):
    task = "augmented" if mode.startswith("aug_") else "key"
    name = mode.split("_")[-1]
    return task, "value" if name == "clipped" else name, name == "clipped"


def sweep(z, hot, k, width, grid, native, credit, rule):
    """Sweep prices on two shortlists, with exact ID tie order.

    No cold candidate outside the native k can enter. Only the first k
    residents matter. Every candidate price column has a separate ledger.
    """
    if rule not in ("value", "clipped", "half"):
        raise ValueError("unexpected sweep rule")
    n, e = z.shape
    if (n % width or native.shape != (n, k) or credit.shape != native.shape
            or np.any((credit < 0) | (credit > 1)) or np.any(~np.isfinite(credit))):
        raise ValueError("invalid shortlist")
    native_key = np.take_along_axis(z, native, -1)
    other = mg._top(np, np.where(hot, z, -np.inf), k)
    same = (other[:, :, None] == native[:, None, :]).any(axis=2)
    refill = np.where(same, -np.inf, np.take_along_axis(z, other, -1))
    order = np.argsort(np.concatenate([native, other], axis=1), axis=1, kind="stable")
    fee = np.asarray(grid, dtype=z.dtype)[:, None, None]
    if not len(fee) or not np.isfinite(fee).all() or np.any(fee <= 0):
        raise ValueError("invalid fee grid")
    if rule == "half":
        _, gamma = finite.schedule(k, width, flat=True).factors[0]
        fee = fee/float(gamma)
    b = n//width
    balance = np.broadcast_to(fee*(~hot), (len(fee), b, e)).copy()
    seen = np.zeros_like(balance, dtype=bool)
    for t in range(width):
        rows = slice(t, n, width)
        ids = np.broadcast_to(native[rows], (len(fee), b, k))
        remain = np.take_along_axis(balance, ids, -1)
        amount = np.minimum(remain, fee*(1.-credit[rows].astype(z.dtype)))
        if rule == "clipped":
            amount = np.maximum(.5*remain, amount)
        elif rule == "half":
            amount = remain
        keys = np.concatenate([native_key[rows]-amount, np.broadcast_to(refill[rows], ids.shape)], axis=2)
        by_id = np.broadcast_to(order[rows], keys.shape)
        sorted_keys = np.take_along_axis(keys, by_id, -1)
        rank = np.argsort(-sorted_keys, axis=-1, kind="stable")[..., :k]
        picks = np.take_along_axis(by_id, rank, -1)
        cutoff = np.take_along_axis(keys, picks[..., -1:], -1)
        selected = (picks[..., None] == np.arange(k)).any(axis=-2)
        prev = np.take_along_axis(seen, ids, -1)
        np.put_along_axis(seen, ids, prev | selected, -1)
        if rule != "value":
            a = np.minimum(amount, np.maximum(0., native_key[rows]-cutoff))
            remain -= a * (.5 if rule == "half" else 1.)
        np.put_along_axis(balance, ids, np.where(selected, 0., remain), -1)
    return seen[:, :, ~hot].sum(axis=(1, 2))


def lookup(xp, mode, z, g, hot, plan):
    if mode in BASE:
        return trial.decide(xp, mode, z, g, hot, plan["prices"]).ids
    fee = plan["prices"][mode]
    if mode == "half":
        return finite.route(z, hot, K, fee, W, flat=True, xp=xp).ids
    task, name, protect = policy(mode)
    values = z if task == "key" else cp.pr.mixture_keys(z, g, hot, K, xp=xp)
    table = xp.array(plan["tables"][task][name], dtype=z.dtype)
    d = cp.route(values, hot, K, fee, W, table, scale=SCALES[task], protect=protect, xp=xp)
    return d.ids if task == "key" else cp.pr._ordered(z, d.ids, xp)


def inputs():
    return (trial.ARTIFACT, trial.REPORT, Path(cp.__file__), Path(finite.__file__),
            Path(cp.pr.__file__), Path(cp.priced_oracle.__file__), Path(audit.__file__),
            Path(trial.__file__), Path(__file__))


def train(layers):
    if len(layers) != trial.LAYERS or any(len(z) != LENGTH for z, _, _ in layers):
        raise ValueError("calibrate on a single pilot passage")
    base = json.loads(trial.REPORT.read_text())["calibration"]
    target = base["target"]
    tables, counts = {}, {}
    grid = {name: [i/1000 for i in range(*((310, 511, 5) if name == "half" else
                                           (340, 541, 5) if name.startswith("aug_") else
                                           (190, 371, 5)))] for name in ("half", *LEARNED)}
    prices = {m: base["prices"][m] for m in BASE if m != "exact"}
    observations = {}
    for task, scale in SCALES.items():
        augmented = task == "augmented"
        data = [audit.prepare(layer, augmented) for layer in layers]
        pairs = [cp.labels(z, h, K, scale, W) for z, h in data]
        model = cp.fit(pairs, K, W)
        tables[task] = {name: model[name].astype(np.float32).tolist() for name in
                        ("value", "occurrence", *(("position",) if not augmented else ()))}
        observations[task] = sum(len(ids) for ids, _ in pairs)
        for z, h in data:
            z = z.astype(np.float32)
            native, codes = cp.features(z, h, K, scale, W)
            for mode, fees in grid.items():
                name, field, protect = policy(mode)
                if name != task:
                    continue
                credit = np.zeros_like(native, dtype=z.dtype) if mode == "half" else model[field][codes]
                rule = "half" if mode == "half" else "clipped" if protect else "value"
                v = sweep(z, h, K, W, fees, native, credit, rule)
                counts[mode] = counts.get(mode, 0)+v
    predicted = {m: base["predicted"][m] for m in prices}
    for mode, fees in grid.items():
        best = int(np.argmin(np.abs(counts[mode]-target)))
        if best in (0, len(fees)-1):
            raise ValueError(f"extend the pilot price grid for {mode}: {fees[best]}")
        prices[mode] = fees[best]
        predicted[mode] = int(counts[mode][best])
    plan = dict(prices=prices, predicted=predicted, tables=tables, target=target, scale=SCALES,
                observations=observations, grid=grid, counts={m: v.tolist() for m, v in counts.items()},
                sha256={p.name: trial.quality.digest(p.read_bytes()) for p in inputs()})
    for m, expected in predicted.items():
        found = sum(trial.union(lookup(np, m, z, g, h, plan), h) for z, g, h in layers)
        if found != expected:
            raise ValueError(f"pilot solver differs from reference for {m}: {expected} vs {found}")
    return plan


def read_plan(path=PLAN):
    plan = json.loads(path.read_text())
    if (plan["sha256"] != {p.name: trial.quality.digest(p.read_bytes()) for p in inputs()}
            or plan["scale"] != SCALES or set(plan["prices"]) != set(MODES)-{"exact"}
            or any(not 0 < p < 1 for p in plan["prices"].values())):
        raise ValueError("stale source, price grid or scale")
    return plan



def score(layers, plan):
    results = {}
    for task, fee in SCALES.items():
        prepared = [audit.prepare(layer, task == "augmented") for layer in layers]
        entries = []
        for z, hot in prepared:
            proposals = {}
            for name, row in plan["tables"][task].items():
                table = np.asarray(row, dtype=z.dtype)
                proposals[name] = cp.route(z, hot, K, fee, W, table)
                if name == "value":
                    proposals["clipped"] = cp.route(z, hot, K, fee, W, table, protect=True)
            entries.append(audit.compare(z, hot, fee, additional=proposals))
        results[task] = audit.pool(entries)
    return results


def evaluate(plan, layers):
    held = [(z[LENGTH:], g[LENGTH:], h) for z, g, h in layers]
    effects = score(held, plan)
    expected = json.loads(OPTIMUM.read_text())["tables"]
    for task, result in effects.items():
        if result["exact_cost"] != expected[task]["second"]["exact_cost"]:
            raise ArithmeticError("fixed cost oracle has changed")
    return {
        "scope": "CPU comparison at a common cost per expert on the second development passage. "
                 "The forward study instead uses the prices fitted to a pilot load count.",
        "evidence": effects, "fee": SCALES, "width": W, "k": K,
        "forward_settings": {k: plan[k] for k in ("target", "prices", "predicted", "observations")},
        "sha256": plan["sha256"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--write-plan", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    data = trial.read(trial.ARTIFACT)
    model = train([(z[:LENGTH], g[:LENGTH], h) for z, g, h in data])
    if args.write_plan:
        # Refuse to overwrite the policy used in an existing forward study.
        with args.plan.open("x") as f:
            f.write(json.dumps(model, indent=2, allow_nan=False)+"\n")
    if read_plan(args.plan) != model:
        raise ValueError("plan cannot be reproduced from pilot")
    payload = json.dumps(evaluate(model, data), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

