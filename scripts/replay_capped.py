#!/usr/bin/env python3
"""Joint realized and expected bounds on fixed additive expert offers.

The exact reference uses rational numbers. For replay we use float64
and verify every reachable payment and every prefix within tolerance.
No gate outputs, model quality or physical transfers are measured here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import rounding_quality as trial
from luckyroute import capped_rounding as exact
from luckyroute._safety import atomic_write_text
from scripts import replay_mass_rounding as replay

CAPS = (2, 3, 4, 8, 20)
E, W = replay.E, replay.W
TOL = 1.e-10


def probabilities(offers, ids, experts, game, advice):
    """Charged in fee units. One marginal survival process per expert."""
    if (offers.shape != ids.shape or offers.shape != advice.shape or offers.ndim != 3
            or offers.shape[1] != game.width or game.cap < 2 or not offers.size
            or offers.dtype.kind not in "fiu" or (offers < 0).any() or not np.isfinite(offers).all()
            or advice.dtype != np.bool_ or ids.dtype.kind not in "iu" or ids.min() < 0
            or ids.max() >= experts or (np.diff(np.sort(ids), axis=-1) == 0).any()):
        raise ValueError("invalid packed offers, IDs, advice or limit")
    b, r = float(game.cap), float(game.factor)
    q0, q1, chance = (np.empty(offers.shape, float) for _ in range(3))
    pending = np.ones((len(ids), experts))
    spent, rent = np.zeros_like(pending), np.zeros_like(pending)
    for t in range(game.width):
        ix = (np.arange(len(ids))[:, None], ids[:, t])
        q, s, a = pending[ix], spent[ix], rent[ix]
        c = np.minimum(offers[:, t], 1.)
        y = s+c
        optional = (q > 0) & (c > 0) & (y < 1.) & (b*y >= 1+s)
        left = game.width-t-1
        required = (q > 0) & ((c >= 1.) | (y > (b-1 if left else b)))
        saturated = (q > 0) & (c > 0) & (y >= 1.) & ~required
        # Only evaluate nontrivial bounds on active rows. For b>=2 the
        # longest remaining suffix dominates for each forced prefix j.
        z = np.minimum(y, 1.)
        lo = np.divide(1+a-r*z, 1-c, out=np.zeros_like(q), where=optional)
        lo = np.maximum(0., lo)
        hi = q.copy()
        for m in range(left, 0, -1):
            slack = r*(1+z-(1-(1-z)/m)**m)-a-1
            upper = np.divide(slack, z-s, out=q.copy(), where=optional & (z > s))
            if (optional & ((lo-upper)*(z-s) > TOL)).any():
                raise ArithmeticError("empty interval")
            hi = np.minimum(hi, upper)
            z = np.maximum(z, (1+z)/b)
        if left:
            upper = np.divide(r-1-a, c, out=q.copy(), where=saturated)
            hi = np.minimum(hi, upper)
        if (optional & ((lo-q)*(1-c) > TOL)).any():
            raise ArithmeticError("cannot meet prefix guarantee")
        chosen = np.minimum(q, np.where(advice[:, t], lo, np.maximum(lo, hi)))
        new = np.where(required, 0., np.where(optional | saturated, chosen, q))
        q0[:, t], q1[:, t] = q, new
        chance[:, t] = np.divide(q-new, q, out=np.zeros_like(q), where=q > 0)
        pending[ix] = new
        spent[ix] = y
        rent[ix] += c*new
    return replay.lottery.Purchases(q0, q1, chance)


def audit(offers, ids, experts, probabilities, factor, cap=None):
    """Expected cost and pathwise payment support, including all early stops.

    Expected violations count (block, layer, expert) trajectories that
    exceed a threshold on at least one positive-cost prefix. Count each
    trajectory at most once, even if an unpaid path exceeded it earlier.
    """
    cum = np.zeros((len(ids), experts))
    cost = np.zeros_like(cum)
    previous = np.ones_like(cum)
    q0, q1, _ = probabilities
    passed = {b: np.zeros_like(cum, bool) for b in CAPS}
    violations = {b: 0. for b in CAPS}
    worst = worst_real = 0.
    for t in range(offers.shape[1]):
        ix = (np.arange(len(ids))[:, None], ids[:, t])
        s = cum[ix]
        before, after = q0[:, t], q1[:, t]
        bought = before-after
        if (not np.array_equal(before, previous[ix]) or (after < 0).any()
                or (bought < 0).any() or ((offers[:, t] == 0) & (bought > 0)).any()
                or not np.isfinite(after).all()):
            raise ArithmeticError("inconsistent purchase probabilities")
        cum[ix] += offers[:, t]
        previous[ix] = after
        cost[ix] += bought + after*offers[:, t]
        opt = np.minimum(1., cum[ix])
        if (cost[ix] > (factor+TOL)*opt).any():
            raise ArithmeticError("expected bound exceeded")
        expected = np.divide(cost[ix], opt, out=np.zeros_like(opt), where=opt > 0)
        on_buy = np.divide(s+1, opt, out=np.zeros_like(opt), where=bought > 0)
        on_rent = np.divide(cum[ix], opt, out=np.zeros_like(opt), where=(after > 0) & (opt > 0))
        worst_real = max(worst_real, float(on_buy.max()), float(on_rent.max()))
        worst = max(worst, float(expected.max()))
        for b in CAPS:
            count = bought*(on_buy > b+TOL) + after*(on_rent > b+TOL)
            violations[b] += float(count[~passed[b][ix]].sum())
            passed[b][ix] |= on_rent > b+TOL
    if cap is not None and worst_real > cap+TOL:
        raise ArithmeticError("pathwise bound exceeded")
    total = np.minimum(1., cum).sum()
    return dict(active=int((cum > 0).sum()), expected_loads=float((q0-q1).sum()),
                ratio=float(cost.sum()/total) if total > 0 else None,
                worst_expected=worst, worst_realized=worst_real, expected_exceedances=violations)


def study(inputs, power, config):
    ids, mass = inputs
    fee = config["fee"]["protected"]
    codes = replay.learner.features(ids, mass**power, E, config["scale"])
    credit = np.asarray(config["table"], np.float32)[codes]
    advice = replay.learner.recommend(mass**power, credit, fee)
    offers = mass**power/fee
    rows = []
    for cap in (None, *CAPS):
        game = exact.solve(W, cap) if cap is not None else None
        ratio = game.factor if game else replay.lottery.ratio(W)
        for policy in ("eager", "learned"):
            if game:
                propose = advice if policy == "learned" else np.ones_like(advice)
                plan = probabilities(offers, ids, E, game, propose)
            else:
                plan = replay.rates((ids, mass, credit), power, fee,
                                    "protected" if policy == "learned" else "random")
            counts = audit(offers, ids, E, plan, float(ratio), cap)
            rows.append(dict(cap=cap, proposal=policy, factor=str(ratio),
                             expected_omitted_mass=float((mass*plan.after).sum()), **counts))
    return dict(decision_fee=fee, comparisons=rows)


def evaluate(development_only=False):
    plan = trial.read_plan(trial.PLAN)
    data = replay.source.read(replay.source.ARTIFACT)
    splits = {"development": replay.pack([(z[trial.T:], g[trial.T:], h) for z, g, h in data])}
    if not development_only:
        held = replay.held
        doc = json.loads(held.exp.REPORT.read_text())
        splits["confirmation"] = replay.pack(held.samples(doc, held.exp.ARCHIVE,
                                                         held.quality.masks_and_penalties()[0]))
    return {
        "evidence": "CPU analytical expectation over a fixed input. Same decision fee at every cap. "
                    "Exceedances count distinct layer-block-expert trajectories in expectation.",
        "width": W, "tolerance": TOL,
        "frontier": {b: dict(bound=str(exact.solve(W, b).factor), witness=exact.solve(W, b).witness)
                     for b in CAPS},
        "objectives": {name: {key: study(inputs, power, plan["objectives"][name])
                              for key, inputs in splits.items()}
                       for power, name in ((1, "mass"), (2, "square"))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw = json.dumps(evaluate(args.development_only), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")

