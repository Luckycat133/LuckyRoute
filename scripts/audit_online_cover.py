#!/usr/bin/env python3
"""Check the uniform-penalty reduction and randomized rule on synthetic CPU inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.online_cover import cover_block, survivor_block
from scripts.audit_deferred import ARCHIVE
from luckyroute.verification import required_cold, rerank_blocks
from luckyroute.verification_oracle import oracle


def encode(requests, k=6):
    """Map arriving incidence rows to strict scores with a common cold penalty.

    k residents, two compulsory cold IDs and m candidate sets. Except for
    those two IDs, no cold use is required until after the staging rows.
    """
    req = np.asarray(requests)
    if (type(k) is not int or not 2 <= k <= 16 or req.dtype != np.bool_
            or req.ndim != 2 or not req.size or not req.any(axis=1).all()):
        raise ValueError("expected nonempty incidence rows and 2..16 slots")
    n, m = req.shape
    e = k+2+m
    scale = e+1
    hot = np.arange(e) < k
    z = np.broadcast_to(np.arange(e), (1+m+n, e)).copy()
    z[:, :k-2] += 100*scale
    z[:, k-1] = 0  # Last resident.
    z[0, k-2] = 1
    z[0, k:k+2] = [60*scale, 59*scale]
    z[1:m+1, k-2] = 20*scale
    z[1:m+1, k:k+2] = [34*scale, 33*scale]
    # x (key 34) can replace the spare resident (20) alongside *any*
    # active set. Without an active set the best pair reaches only 54.
    z[m+1:, k-2] = 20*scale
    z[m+1:, k] = 34*scale
    active = 40*scale-np.arange(m)
    z[1+np.arange(m), k+2+np.arange(m)] = active
    z[m+1:, k+2:] = np.where(req, active, z[m+1:, k+2:])
    adjusted = z - (~hot)*30*scale
    if any(np.any(np.diff(np.sort(a, axis=1), axis=1) == 0) for a in (z, adjusted)):
        raise AssertionError("unexpected tie")
    first = np.argsort(-adjusted, axis=1)[:, :k]
    if (set(first[0]) != set(range(k-2)) | {k, k+1}
            or not np.array_equal(first[1:m+1, -1], k+2+np.arange(m))
            or not np.array_equal(first[m+1:, -1], k+2+req.argmax(axis=1))):
        raise AssertionError("incorrect proposal")
    return z, first, hot


def _greedy(z, first, hot):
    return rerank_blocks(z[None], first[None], hot, "deferred")[0]


def _optimum(z, first, hot, greedy):
    mandatory = required_cold(z[None], first[None], hot, prefix=True)[0]
    result = oracle(z, first, hot, mandatory, greedy)
    if result["lower"] != result["upper"]:
        raise AssertionError("unresolved offline union")
    return result["lower"]


def check_reduction(m=3, n=3):
    rows = [x for x in product([False, True], repeat=m) if any(x)]
    counts = {}
    for case in product(rows, repeat=n):
        a = np.array(case)
        best = next(j for j in range(1, m+1) if any(a[:, ids].any(1).all()
                    for ids in combinations(range(m), j)))
        z, first, hot = encode(a)
        opt = _optimum(z, first, hot, _greedy(z, first, hot))
        if opt != 2+best:
            raise AssertionError("optimal unions differ from set cover")
        counts[str(best)] = counts.get(str(best), 0)+1
    return dict(sets=m, arrivals=n, cases=sum(counts.values()), by_cover_size=counts)


def nested(n, seeds):
    # This one fixed order is adversarial for the deterministic tie-free
    # greedy rule. It is independent of every ticket used by the experiment.
    z, first, hot = encode(np.triu(np.ones((n, n), bool)))
    greedy = _greedy(z, first, hot)
    opt = _optimum(z, first, hot, greedy)
    k = first.shape[1]
    if opt != 3 or len(set(greedy.ravel())-set(range(k))) != 2+n:
        raise AssertionError("unexpected deterministic cost")
    costs, survivors, failures = [], [], []
    fixed = None
    for seed in range(seeds):
        out = cover_block(z, first, hot, seed=seed)
        if fixed is not None and fixed != (out.updates, out.weights):
            raise AssertionError("randomness leaked into covering updates")
        fixed = out.updates, out.weights
        if (not (opt <= out.cost <= n+2) or out.updates > opt*out.scale.bit_length()
                or np.any(np.take_along_axis(z, out.choices, axis=1).sum(1)
                          < np.take_along_axis(z, first, axis=1).sum(1))):
            raise AssertionError("infeasible policy or charge")
        trial = survivor_block(z, first, hot, seed=seed)
        if trial.switch is not None or trial.cost < opt:
            raise AssertionError("nested instance should have a common completion")
        survivors.append(trial.cost)
        costs.append(out.cost)
        failures.append(out.fallbacks)
    return dict(sets=n, width=len(first), k=k, optimum=opt, deferred=n+2, updates=out.updates,
                multiplier=out.multiplier, scale=out.scale, costs=costs, fallback_rows=failures,
                survivor=survivors, survivor_expectation=str(2+sum(Fraction(1, i) for i in range(1, n+1))))


def fixed_gates():
    """Exact priority expectation on the short-horizon minimum-cost fallback.

    A skipped block has no earlier proposal outstanding before any later
    row. Until the last row, the only possible minimum purchase set then
    contains *all* newly proposed IDs. The last row has the same minimum
    count under all priorities. Thus skipped blocks share the base cost.
    """
    reference = json.loads((ROOT/"benchmarks/results/deferred.json").read_text())
    counts = Counter()
    lo = hi = greedy = 0
    expected = Fraction()
    with np.load(ARCHIVE, allow_pickle=False) as d:
        if str(d["source"]) != reference["keys_and_masks_sha256"]:
            raise ValueError("residual archive digest disagrees with gate replay")
        common = int(d["common_loads"])
        traces = zip(d["keys"], d["first"], d["hot"])
        for z, p, hot in traces:
            sample = survivor_block(z, p, hot)
            pool = sample.first_pool
            if len(pool) > 6:
                raise ValueError("priority enumeration is too large")
            suffix = sorted(set(range(len(hot)))-set(pool))
            charges = []
            for pre in permutations(pool):
                trial = survivor_block(z, p, hot, priority=list(pre)+suffix)
                if (trial.first_pool != pool or trial.switch != sample.switch
                        or np.any(np.take_along_axis(z, trial.choices, axis=1).sum(1, dtype=np.float64)
                                  < np.take_along_axis(z, p, axis=1).sum(1, dtype=np.float64))):
                    raise AssertionError("invalid priority experiment")
                charges.append(trial.cost)
            cost = int((~hot[np.unique(_greedy(z, p, hot))]).sum())
            counts["pool_"+str(len(pool))] += 1
            counts["switches"] += int(sample.switch is not None)
            counts["improvable"] += min(charges) < cost
            counts["worsenable"] += max(charges) > cost
            if len(set(charges)) > 1:
                if len(pool) != 2 or max(charges)-min(charges) != 1:
                    raise AssertionError("priority-sensitive cases changed")
                counts["sensitive_pairs"] += 1
            greedy += cost
            expected += Fraction(sum(charges), len(charges))
            lo += min(charges)
            hi += max(charges)
    if (common+greedy != reference["deferred"] or common+lo < reference["offline"]
            or sum(v for k, v in counts.items() if k.startswith("pool_")) != reference["screened"]):
        raise AssertionError("inconsistent cost accounting")
    return dict(evidence="CPU on captured keys. Independent uniform priorities per block. "
                         "Best and worst priorities chosen separately per block use hindsight.",
                width=reference["width"], blocks=reference["blocks"], screened=reference["screened"],
                offline=reference["offline"], minimum=common+greedy, best=common+lo, worst=common+hi,
                expectation=str(common+expected), details=dict(sorted(counts.items())))

def audit():
    return dict(evidence="Synthetic strict uniform penalties except fixed_gates. CPU only. Seed equals zero-based array position.",
                exhaustive=check_reduction(), nested=[nested(n, 32) for n in (32, 192)],
                fixed_gates=fixed_gates())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, report)
    else:
        print(report, end="")

