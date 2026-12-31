#!/usr/bin/env python3
"""CPU-only objective audit on the discrete, frozen allocation grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text
from luckyroute.joint_allocator import solve_generic_joint_allocation

GRID = ROOT / "artifacts" / "verification_grid.npz"
BUDGETS = (5120, 6400, 7040, 7680, 8960, 10240)


def price_and_repair(tables, total, lam, priority, bounds):
    """Historical search, including its arbitrary off-grid final adjustment.

    Row order, number of bisections and priority tie order are significant.
    Treat an absent (capacity, penalty) as unscorable, never as a zero cost.
    """
    low, high = bounds
    costs = [np.array([kl + lam * m for _, _, m, kl in layer]) for layer in tables]
    caps = [np.array([r[0] for r in layer]) for layer in tables]

    def priced(mu):
        return [int(np.argmin(c + mu * k)) for k, c in zip(caps, costs)]

    def size(choices):
        return sum(int(k[i]) for k, i in zip(caps, choices))

    lo, hi = 0., .05
    for _ in range(24):
        if size(priced(hi)) <= total:
            break
        hi *= 2
    best = [0] * len(tables)
    key = (abs(size(best) - total), float("inf"))
    for _ in range(52):
        mu = (lo + hi) / 2
        choice = priced(mu)
        used = size(choice)
        candidate = (abs(used - total), sum(c[i] for c, i in zip(costs, choice)))
        if candidate < key:
            best, key = choice, candidate
        if used == total:
            break
        if used > total:
            lo = mu
        else:
            hi = mu

    selected = [layer[i] for layer, i in zip(tables, best)]
    repaired = [row[0] for row in selected]
    diff = total - sum(repaired)
    for i in sorted(range(len(tables)), key=priority.__getitem__, reverse=diff > 0):
        if not diff:
            break
        step = min(high - repaired[i], max(low - repaired[i], diff))
        repaired[i] += step
        diff -= step
    if diff:
        raise ValueError("repair failed to reach budget")
    return selected, repaired


def objective(tables, caps, lam, deltas=None):
    total = 0.
    for i, layer in enumerate(tables):
        value = min((kl + lam * miss for c, d, miss, kl in layer
                     if c == caps[i] and (deltas is None or d == deltas[i])), default=None)
        if value is None:
            return None
        total += value
    return total


def compare(tables, total, lam, priority, bounds):
    caps, deltas = solve_generic_joint_allocation(tables, total, lam, priority, bounds)
    optimum = objective(tables, caps, lam, deltas)
    if sum(caps) != total or optimum is None:
        raise AssertionError("DP returned invalid rows")
    priced, repaired = price_and_repair(tables, total, lam, priority, bounds)
    fixed = objective(tables, repaired, lam, [r[1] for r in priced])
    adjusted = objective(tables, repaired, lam)
    if adjusted is not None and adjusted < optimum - 1e-12:
        raise AssertionError("feasible solution beats DP")
    gap = None if fixed is None else fixed - optimum
    return {
        "budget": total, "exact_objective": optimum, "priced_size": sum(r[0] for r in priced),
        "changed_layers": sum(r[0] != c for r, c in zip(priced, repaired)),
        "repaired_obj_fixed_delta": fixed, "repaired_obj_reopt_delta": adjusted,
        "objective_gap": gap, "relative_gap": None if gap is None or not optimum else gap / optimum,
    }


def run_audit(grid_path=GRID, budgets=BUDGETS):
    with np.load(grid_path, allow_pickle=False) as grid:
        rows = grid["rows"]
        priority = grid["priorities"].tolist()
        lam = float(grid["lam"].item())
    tables = [[] for _ in priority]
    if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all():
        raise ValueError("invalid grid")
    for layer, cap, d, miss, kl in rows:
        if layer != int(layer) or not 0 <= layer < len(tables) or cap != int(cap):
            raise ValueError("invalid layer or capacity")
        tables[int(layer)].append((int(cap), float(d), float(miss), float(kl)))
    bounds = (int(rows[:, 1].min()), int(rows[:, 1].max()))
    return {
        "evidence": "CPU objective on an empirical cost grid. No execution or output quality estimates.",
        "grid_sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(), "lambda": lam,
        "budgets": [compare(tables, total, lam, priority, bounds) for total in budgets],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=Path, default=GRID)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    args = ap.parse_args(argv)
    report = json.dumps(run_audit(args.grid, args.budgets), indent=2, allow_nan=False)
    if args.out:
        atomic_write_text(args.out, report + "\n")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
