#!/usr/bin/env python3
"""CPU comparisons of first-use charges and within-row purchase concentration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import mass_advice as learner, mass_rounding as lottery
from luckyroute._safety import atomic_write_text
from scripts import replay_priced as source, summarize_continuation as held

W, K, E = source.WIDTH, source.K, source.E
MODES = ("single", "cumulative", "deterministic", "random", "delay", "project", "proposal", "protected")
SEED, TRIALS = 251101, 32


def pack(layers):
    ids, costs = [], []
    for z, g, hot in layers:
        top = source.mg._top(np, z, K)
        score = np.take_along_axis(g, top, axis=1).astype(float)
        mass = score/score.sum(1, keepdims=True)
        ids.append(top)
        costs.append(np.where(hot[top], 0., mass))
    return (np.concatenate(ids).reshape(-1, W, K).astype(int),
            np.concatenate(costs).reshape(-1, W, K))


def rates(inputs, power, fee, mode):
    ids, mass, credit = inputs
    offers = mass**power
    advice = learner.recommend(offers, credit, fee) if mode in ("protected", "proposal") else None
    method = "project" if mode == "protected" else mode
    return lottery._rates(offers, fee, W, method, positions=ids, experts=E, advice=advice)


def expectation(inputs, power, fee, mode):
    """Also check every prefix of every recorded (block, expert) sequence."""
    ids, mass, _ = inputs
    offers = mass**power
    plan = rates(inputs, power, fee, mode)
    bills = fee*(plan.before-plan.after) + offers*plan.after
    totals = np.zeros((len(ids), E))
    costs = np.zeros_like(totals)
    peak = 0.
    for t in range(W):
        ix = (np.arange(len(ids))[:, None], ids[:, t])
        costs[ix] += bills[:, t]
        totals[ix] += offers[:, t]
        offline = np.minimum(totals[ix], fee)
        worst = np.divide(costs[ix], offline, out=np.zeros_like(offline), where=offline > 0)
        if np.any((offline == 0) & (costs[ix] > 0)):
            raise ArithmeticError("nonzero cost at zero optimum")
        peak = max(peak, worst.max())
    opt = np.minimum(totals, fee).sum()
    upper = dict(cumulative=2., deterministic=float(lottery.deterministic_ratio(W)),
                 single=W, proposal=float("inf")).get(
        mode, float(lottery.ratio(W)))
    if not opt > 0 or peak > upper + 1.e-11:
        raise ArithmeticError("cost check failed")
    return dict(fee=fee, expected_loads=float((plan.before-plan.after).sum()),
                expected_omission=float((plan.after*offers).sum()),
                expected_omitted_mass=float((plan.after*mass).sum()),
                expected_cost=float(bills.sum()), optimum=float(opt), ratio=float(bills.sum()/opt),
                peak_prefix_ratio=float(peak))


def match(inputs, power, target):
    """Choose by expected purchases, before seeing any evaluation costs or draws."""
    choices = {}
    for mode in MODES:
        low, high = 0, 16 * (1 << 26)
        while high-low > 1:
            mid = (low+high)//2
            plan = rates(inputs, power, mid/2**26, mode)
            if (plan.before-plan.after).sum() > target:
                low = mid
            else:
                high = mid
        choices[mode] = min(
            [expectation(inputs, power, i/2**26, mode) for i in (low, high) if i],
            key=lambda v: (abs(v["expected_loads"]-target), v["fee"]))
        if abs(choices[mode]["expected_loads"]-target) > 5:
            raise ArithmeticError("pilot costs could not be matched")
    return choices


def concentration(inputs, power, fee, *, mode="random", trials=TRIALS):
    ids, mass, _ = inputs
    schedule = rates(inputs, power, fee, mode)
    results = {}
    for balanced, seed in ((False, SEED), (True, SEED+1)):
        rng = np.random.default_rng(seed)
        hist = np.zeros(K+1, dtype=np.int64)
        omitted = 0.
        for _ in range(trials):
            shape = ids.shape[:-1] if balanced else ids.shape
            new = lottery.draw(schedule, ids, mass, E, rng.random(shape), balanced=balanced)
            hist += np.bincount(new.sum(-1).ravel(), minlength=K+1)
            bought = np.zeros((len(ids), E), dtype=bool)
            for t in range(W):
                ix = (np.arange(len(ids))[:, None], ids[:, t])
                if np.any(bought[ix] & new[:, t]):
                    raise ArithmeticError("repeated purchase")
                bought[ix] |= new[:, t]
                omitted += np.sum(mass[:, t]*(~bought[ix]))
        mean = np.dot(hist, np.arange(K+1))/hist.sum()
        var = np.dot(hist, (np.arange(K+1)-mean)**2)/hist.sum()
        results["systematic" if balanced else "independent"] = dict(
            row_histogram=hist.tolist(), mean_loads=float(mean*len(ids)*W),
            mean_omitted_mass=float(omitted/trials), row_variance=float(var),
            fraction_three_or_more=float(hist[3:].sum()/hist.sum()), seed=seed)
    return results


def compare(inputs, power, fixed, calibration):
    match_table = {m: expectation(inputs, power, calibration[m]["fee"], m) for m in MODES}
    return dict(layer_positions=len(inputs[0])*W,
                common_fee={m: expectation(inputs, power, fixed, m) for m in MODES},
                matched=match_table,
                sampled={m: concentration(inputs, power, match_table[m]["fee"], mode=m)
                         for m in ("random", "delay", "project", "protected")})


def evaluate(development_only=False):
    pilot = source.read(source.ARTIFACT)
    calibration = pack([(z[:source.LENGTH], g[:source.LENGTH], h) for z, g, h in pilot])
    studies = {"development": pack([(z[source.LENGTH:], g[source.LENGTH:], h) for z, g, h in pilot])}
    base = json.loads(source.REPORT.read_text())["calibration"]
    target = base["target"]
    if not development_only:
        doc = json.loads(held.exp.REPORT.read_text())
        studies["confirmation"] = pack(held.samples(doc, held.exp.ARCHIVE, held.quality.masks_and_penalties()[0]))
    data = {}
    for power, name in ((1, "mass"), (2, "square")):
        fixed = base["prices"][name]
        table = learner.fit(calibration[0], calibration[1]**power, E, fixed)

        def with_credit(x):
            codes = learner.features(x[0], x[1]**power, E, fixed)
            return (*x, table[codes])

        fit = match(with_credit(calibration), power, target)
        data[name] = dict(calibration=fit, table_sha256=hashlib.sha256(table.astype("<f4").tobytes()).hexdigest(),
                          **{key: compare(with_credit(value), power, fixed, fit) for key, value in studies.items()})
    return dict(scope="CPU replay on fixed scores. Analytical expected costs. Empirical row histograms "
                      "over fresh random draws on the same fixed trajectories. No vocabulary loss or timing.",
                trials=TRIALS, target=target, width=W, bound=str(lottery.ratio(W)),
                deterministic_bound=str(lottery.deterministic_ratio(W)), objectives=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--out", type=Path)
    argv = p.parse_args()
    raw = json.dumps(evaluate(argv.development_only), indent=2, allow_nan=False)+"\n"
    if argv.out:
        atomic_write_text(argv.out, raw)
    else:
        print(raw, end="")
