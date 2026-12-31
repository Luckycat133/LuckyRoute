#!/usr/bin/env python3
"""Exact offline comparisons on the two fixed-input development passages.

The objective charges the same fee to every candidate. These prices were
previously chosen for the residual rule. This is neither a comparison at a
matched request count nor evidence of language quality.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import finite_price as finite, priced_oracle, priced_reuse as pricing
from luckyroute._safety import atomic_write_text
from scripts import replay_priced as trial

KEY_FEE = .210
MIX_FEE = .375
K, WIDTH = trial.K, trial.WIDTH


def compare(z, hot, fee, *, additional=None):
    blocks = z.reshape(-1, WIDTH, z.shape[1])
    opts = [priced_oracle.solve(b, hot, K, fee) for b in blocks]
    offline = np.array([float(v.cost) for v in opts])
    native = trial.mg._top(np, z, K)
    decisions = {"native": pricing.Decision(native, native, None),
                 "purchase": pricing.residual_price(z, hot, K, fee, WIDTH, carry=False),
                 "residual": pricing.residual_price(z, hot, K, fee, WIDTH),
                 "half": finite.route(z, hot, K, fee, WIDTH, flat=True),
                 "horizon": finite.route(z, hot, K, fee, WIDTH)}
    if additional:
        decisions.update(additional)
    bounds = {"residual": K+1, "clipped": K+1, "half": float(finite.schedule(K, WIDTH, flat=True).ratio),
              "horizon": float(finite.schedule(K, WIDTH).ratio)}
    chosen = np.concatenate([v.ids for v in opts])
    decisions["offline"] = pricing.Decision(chosen, native, None)
    records = {}
    for name, d in decisions.items():
        ids = d.ids
        if d.charge is None or name == "purchase":
            # Purchase-only has no valid supporting charges on the omitted
            # experts. Validate its choices without using its dual objective.
            d = pricing.Decision(ids, native, np.zeros_like(ids, dtype=np.float64))
        cert = pricing.certificate(z, hot, d, fee, WIDTH)
        objective = cert["objective"]
        eps = 1.e-10
        if (np.any(objective < offline-eps) or np.any(cert["lower"] > offline+eps)
                or name in bounds and np.any(objective > bounds[name]*cert["lower"]+eps)
                or name == "offline" and np.any(np.abs(objective-offline) > eps)):
            raise ArithmeticError(f"certificate failure for {name}")
        records[name] = {
            "cost": float(objective.sum()), "loads": int(cert["loads"].sum()),
            "loss": float(cert["key_loss"].sum()), "at_optimum": int((objective<=offline+eps).sum()),
            "dual": float(cert["lower"].sum()) if name in bounds else 0.,
        }
    counts = dict(repeated=sum(v.repeated for v in opts), branches=sum(v.branches for v in opts),
                  leaves=sum(v.leaves for v in opts), blocks=len(opts))
    return counts, records, sum((r.cost for r in opts), Fraction(0))


def pool(comparisons):
    n = [a[0] for a in comparisons]
    vals = [a[1] for a in comparisons]
    optimum = sum((a[2] for a in comparisons), Fraction(0))
    stats = {k: sum(r[k] for r in n) for k in n[0]}
    records = {}
    for name in vals[0]:
        entry = {k: sum(r[name][k] for r in vals) for k in vals[0][name]}
        if entry["dual"] == 0:
            del entry["dual"]
        records[name] = dict(entry, ratio=entry["cost"]/float(optimum))
    return dict(search=stats, exact_cost=str(optimum), policies=records)


def prepare(layer, augmented):
    z, g, hot = layer
    # Define the augmented keys at the precision of the stored forward.
    utility = pricing.mixture_keys(z, g, hot, K) if augmented else z
    return utility.astype(np.float64), hot


def evaluate(path=trial.ARTIFACT):
    layers = trial.read(path)
    tables = {}
    for mode, fee in (("key", KEY_FEE), ("augmented", MIX_FEE)):
        prepared = [prepare(row, mode == "augmented") for row in layers]
        tables[mode] = {}
        for i, name in enumerate(("first", "second")):
            sl = slice(i*trial.LENGTH, (i+1)*trial.LENGTH)
            tables[mode][name] = pool([compare(z[sl], h, fee) for z, h in prepared])
    return {
        "scope": "Fixed inputs. CPU-only development comparison. Fees common across policies within each table.",
        "fee": {"key": KEY_FEE, "augmented": MIX_FEE}, "width": WIDTH, "rank": K,
        "at_optimum_tolerance": 1.e-10, "tables": tables,
        "sha256": {p.name: trial.quality.digest(p.read_bytes()) for p in
                   (path, Path(finite.__file__), Path(priced_oracle.__file__), Path(pricing.__file__),
                    Path(trial.__file__), Path(__file__))},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=trial.ARTIFACT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    output = json.dumps(evaluate(args.archive), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")

