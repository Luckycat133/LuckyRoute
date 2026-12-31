#!/usr/bin/env python3
"""Calibrate online prices and audit fixed-key objectives without a model.

Publish only the native and resident shortlists needed for the comparison.
The first and second passages of the development study are used here.
A separate forward study assesses downstream quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import verification_quality as quality
from luckyroute import mass_guard as mg, priced_reuse as price, uniform_reuse
from luckyroute._safety import atomic_write_text
from scripts.replay_transfer_guard import read_counts, COUNTS

ARTIFACT = ROOT / "artifacts/priced_shortlists.npz"
REPORT = ROOT / "benchmarks/results/priced_replay.json"
LENGTH, WIDTH, K, E, LAYERS = 512, quality.WIDTH, quality.K, 384, 40
PRICES = tuple(i/1000 for i in range(145, 276, 5))
MODES = ("exact", "parallel", "uniform_recover", "purchases", "residual",
         "single_mass", "mass", "square", "mixture", "mixture_residual")
MIXED = ("mixture", "mixture_residual")
KEY = ("uniform_recover", "purchases", "residual", *MIXED)
OMIT = ("single_mass", "mass", "square")


def encode(folder, target):
    """Discard unneeded columns. Native and resident lists may overlap."""
    keys, scores = [np.load(folder/f"{name}.npy", mmap_mode="r", allow_pickle=False)
                    for name in ("keys", "scores")]
    if keys.shape != (LAYERS, 16*LENGTH, E) or keys.shape != scores.shape:
        raise ValueError("expected the full native development capture")
    masks = quality.masks_and_penalties()[0]
    rows = []
    digest = hashlib.sha256()
    for z, hot in zip(keys, masks):
        top = mg._top(np, z, K)
        digest.update(top.astype("<u4").tobytes())
        local = mg._top(np, np.where(hot, z[:2*LENGTH], -np.inf), K)
        rows.append(np.concatenate((top[:2*LENGTH], local), axis=-1))
    if digest.hexdigest() != read_counts(COUNTS)[1]:
        raise ValueError("native trajectory does not match the development report")
    ids = np.stack(rows)
    with target.open("xb") as f:
        np.savez_compressed(
            f, ids=ids.astype(np.uint16), route_sha256=digest.hexdigest(),
            keys=np.take_along_axis(keys[:, :2*LENGTH], ids, -1).astype("<f4"),
            scores=np.take_along_axis(scores[:, :2*LENGTH], ids, -1).astype("<f4"))


def decode(ids, keys, scores, hot):
    """Preserve ID tie breaks and native weights when reconstructing the shortlist."""
    if (hot.dtype != np.bool_ or hot.ndim not in (1, 2)
            or hot.ndim == 2 and len(hot) != len(ids) or np.any(hot.sum(-1) < K)):
        raise ValueError("expected a full boolean roster for each row")
    size = hot.shape[-1]
    if (ids.shape != keys.shape or keys.shape != scores.shape or ids.ndim != 2 or not len(ids)
            or ids.shape[1] != 2*K or ids.dtype != np.uint16 or np.any(ids >= size)
            or not np.all(np.isfinite(keys)) or not np.all(np.isfinite(scores))
            or np.any(scores < 0) or np.min(keys) <= -1.e6):
        raise ValueError("invalid shortlist")
    z = np.full((len(ids), size), -1.e7, dtype=np.float32)
    g = np.zeros_like(z)
    np.put_along_axis(z, ids, keys, -1)
    np.put_along_axis(g, ids, scores, -1)
    if (not np.array_equal(np.take_along_axis(z, ids, -1), keys)
            or not np.array_equal(np.take_along_axis(g, ids, -1), scores)
            or not np.array_equal(mg._top(np, z, K), ids[:, :K])
            or not np.array_equal(mg._top(np, np.where(hot, z, -np.inf), K), ids[:, K:])):
        raise ValueError("inconsistent native or resident shortlist")
    return z, g


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["route_sha256"]) != read_counts(COUNTS)[1]:
            raise ValueError("different native trajectory")
        data = [archive[key] for key in ("ids", "keys", "scores")]
    if any(v.shape != (LAYERS, 2*LENGTH, 2*K) for v in data):
        raise ValueError("expected 40 layers and two complete passages")
    masks = quality.masks_and_penalties()[0]
    return [(*decode(*layer, hot), hot) for layer, hot in zip(zip(*data), masks)]


def decide(xp, mode, z, g, hot, plan):
    if mode == "exact":
        chosen = mg._top(xp, z, K)
        return price.Decision(chosen, chosen, None)
    amount = plan[mode]
    if mode in MIXED:
        adj = price.mixture_keys(z, g, hot, K, xp=xp)
        if mode == "mixture_residual":
            priced = price.residual_price(adj, hot, K, amount, WIDTH, xp=xp)
            return priced._replace(ids=price._ordered(z, priced.ids, xp))
        ids = uniform_reuse.select_uniform(adj, hot, K, amount, WIDTH, xp=xp)
        return price.Decision(price._ordered(z, ids, xp), mg._top(xp, z, K), None)
    if mode in ("purchases", "residual"):
        return price.residual_price(z, hot, K, amount, WIDTH, carry=mode == "residual", xp=xp)
    if mode in OMIT:
        return price.omission(z, g, hot, K, amount, WIDTH, power=2 if mode == "square" else 1,
                              carry=mode != "single_mass", xp=xp)
    if mode == "uniform_recover":
        ids = uniform_reuse.select_uniform(z, hot, K, amount, WIDTH, xp=xp)
    elif mode == "parallel":
        curve = mg.frontier(z, g, hot, K, xp=xp)
        ids = mg.select(z, curve, amount, WIDTH, xp=xp)
    else:
        raise ValueError("unknown priced routing method")
    return price.Decision(ids, mg._top(xp, z, K), None)


def union(ids, hot):
    return int((mg.membership(ids, len(hot)).reshape(-1, WIDTH, len(hot)).any(1) & ~hot).sum())


def critical(z, g, hot, mode):
    """A block incurs a load exactly when the peak prefix rent exceeds its price."""
    if mode not in OMIT:
        raise ValueError("rent thresholds require an omission policy")
    native = mg._top(np, z, K)
    values = np.take_along_axis(g, native, -1)
    weights = values/values.sum(-1, keepdims=True)
    if mode == "square":
        weights *= weights
    contributions = np.zeros_like(g)
    np.put_along_axis(contributions, native, weights, -1)
    part = contributions.reshape(-1, WIDTH, len(hot))[:, :, ~hot]
    total = part.max(1) if mode == "single_mass" else part.cumsum(axis=1)[:, -1]
    return total[total > 0.]


def threshold(critical_values, target):
    """Smallest price attaining the closest count, breaking cost ties toward more loads."""
    if (critical_values.ndim != 1 or not np.isfinite(critical_values).all()
            or np.any(critical_values <= 0) or type(target) is not int or target < 0):
        raise ValueError("expected positive finite rents and nonnegative integer target")
    values, freq = np.unique(critical_values, return_counts=True)
    counts = len(critical_values)-np.r_[0, freq.cumsum()]
    index = np.argmin(np.abs(counts-target))
    return float(np.r_[0., values][index]), int(counts[index])


def fit(layers):
    """Choose prices by union count on the pilot only. No monotonicity assumption for key rules."""
    tau = quality.mass_threshold()
    target = 0
    grid = {m: np.zeros(len(PRICES), np.int64) for m in KEY}
    rents = {m: [] for m in OMIT}
    trials = {m: [round(p + (.15 if m in MIXED else 0.), 3) for p in PRICES] for m in KEY}
    for z, g, hot in layers:
        curve = mg.frontier(z, g, hot, K)
        target += union(mg.select(z, curve, tau, WIDTH), hot)
        for mode in KEY:
            for i, amount in enumerate(trials[mode]):
                res = decide(np, mode, z, g, hot, {mode: amount})
                grid[mode][i] += union(res.ids, hot)
        for mode in OMIT:
            rents[mode].append(critical(z, g, hot, mode))
    plan = {"parallel": tau}
    predicted = {"parallel": target}
    for mode, costs in grid.items():
        i = int(np.argmin(np.abs(costs-target)))
        plan[mode], predicted[mode] = trials[mode][i], int(costs[i])
    for mode, rows in rents.items():
        plan[mode], predicted[mode] = threshold(np.concatenate(rows), target)
    return dict(target=target, prices=plan, predicted=predicted, grid=trials,
                costs={key: v.tolist() for key, v in grid.items()})


def metrics(z, g, hot, mode, plan):
    d = decide(np, mode, z, g, hot, plan)
    exact = np.take_along_axis(g, d.native, -1)
    alt = np.take_along_axis(g, d.ids, -1)
    kept = np.take_along_axis(mg.membership(d.ids, len(hot)), d.native, -1)
    original = exact.sum(-1, dtype=np.float64)
    common = (kept*exact).sum(-1, dtype=np.float64)
    tv = 1.-common/np.maximum(original, alt.sum(-1, dtype=np.float64))
    omitted = (1-kept)*exact/original[:, None]
    key_loss = (np.take_along_axis(z, d.native, -1).sum(dtype=np.float64) -
                np.take_along_axis(z, d.ids, -1).sum(dtype=np.float64))
    loads = union(d.ids, hot)
    row = dict(loads=loads, key_loss=float(key_loss), tv=float(tv.sum()), omitted=float(omitted.sum()),
               squared=float(np.square(omitted).sum()))
    if mode in ("purchases", "residual", "mixture_residual"):
        utility = price.mixture_keys(z, g, hot, K) if mode in MIXED else z
        cert = price.certificate(utility, hot, d, plan[mode], WIDTH)
        if mode != "purchases" and np.any(cert["objective"] > (K+1)*cert["lower"] + 2.e-4):
            raise ValueError("invalid key loss certificate")
        if mode in MIXED and abs(cert["key_loss"].sum()-row["key_loss"]-row["omitted"]) > .001:
            raise ValueError("inconsistent augmented key objective")
        row.update(lower=float(cert["lower"].sum()), objective=float(cert["objective"].sum()))
    if mode in OMIT:
        amount = plan[mode]
        full = critical(z, g, hot, "square" if mode == "square" else "mass")
        lower = float(np.minimum(full.astype(np.float64), amount).sum())
        cost = row["squared" if mode == "square" else "omitted"] + amount*loads
        if abs(float(d.charge.sum(dtype=np.float64)) - lower) > 2.e-4:
            raise ValueError("mismatched offline objective")
        if mode != "single_mass" and cost > 2*lower + 2.e-4:
            raise ValueError("invalid rent certificate")
        row.update(lower=lower, objective=cost)
    return row


def common_prices(totals, prices):
    """All methods at the same accounting price, with one bound per objective.

    Candidate decisions keep their own fitted parameters. Only the cost
    calculation changes. This avoids comparing ratios with different
    denominators and shows the difference between matching and optimizing.
    """
    results = {}
    for mode, terms in (("residual", ("key_loss",)), ("mixture_residual", ("key_loss", "omitted")),
                        ("mass", ("omitted",)), ("square", ("squared",))):
        amount = prices[mode]
        lower = totals[mode]["lower"]
        scores = {name: sum(row[t] for t in terms) + row["loads"] * amount
                  for name, row in totals.items()}
        if lower > min(scores.values()) + .02 or abs(scores[mode]-totals[mode]["objective"]) > .02:
            raise ValueError("inconsistent lower bound or common-price objective")
        results[mode] = dict(terms=list(terms), price=amount, lower=lower, objective=scores)
    return results


def evaluate(path=ARTIFACT):
    layers = read(path)
    pilot = [(z[:LENGTH], g[:LENGTH], h) for z, g, h in layers]
    fit_result = fit(pilot)
    result = {}
    for i, name in enumerate(("pilot", "development")):
        result[name] = {}
        sl = slice(i*LENGTH, (i+1)*LENGTH)
        for mode in MODES:
            rows = [metrics(z[sl], g[sl], h, mode, fit_result["prices"]) for z, g, h in layers]
            totals = {k: sum(m[k] for m in rows) for k in rows[0]}
            if not i and mode != "exact" and totals["loads"] != fit_result["predicted"][mode]:
                raise ValueError(f"pilot cost mismatch for {mode}")
            result[name][mode] = totals
    inputs = (path, Path(price.__file__), Path(mg.__file__), Path(uniform_reuse.__file__),
              COUNTS, quality.THRESHOLDS, quality.PROFILE, quality.GRID)
    comparison = {k: common_prices(v, fit_result["prices"]) for k, v in result.items()}
    return dict(model="DeepSeek-V4.1", evidence="CPU replay on two development passages, fixed inputs",
                positions_per_split=LENGTH, layers=LAYERS, width=WIDTH, k=K, calibration=fit_result,
                sha256={p.name: quality.digest(p.read_bytes()) for p in inputs},
                common_prices=comparison, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encode", type=Path, help="Optional private capture directory")
    parser.add_argument("--archive", default=ARTIFACT, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.encode:
        encode(args.encode, args.archive)
    raw = json.dumps(evaluate(args.archive), allow_nan=False, indent=2) + "\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")
