"""Explicit independent priority simulations, random-order average and budget checks."""
from fractions import Fraction
from itertools import permutations, product
from random import Random

import numpy as np
import pytest

from luckyroute.pin_curve import stack_curve
from luckyroute.pin_priority import priority_curve, random_curve
from scripts.audit_pin_priority import allocate, compare, greedy_cost

TRACE = (
    ([0, 1, 2], {0, 1}),
    ([0, 2, 3], {0, 2}),
    ([1, 3, 4], {1, 3}),
    ([0, 1, 4], {0, 4}),
    ([0, 2, 3, 4], {2}),
)


def literal(rows, capacity, window=2, buy=3, omit=1, order=None):
    pins = set()
    misses = 0
    for t, (native, paid) in enumerate(rows):
        misses += len(set(native)-set(paid)-pins)
        def key(i):
            if order is not None:
                return -order.index(i)
            last = max(j for j in range(t+1) if i in rows[j][0])
            score = sum(buy if i in b else omit
                        for x, b in rows[max(0, t-window+1):t+1] if i in x)
            return score, last, -rows[last][0].index(i)
        pins = set(sorted(pins.union(paid), key=key, reverse=True)[:capacity])
    return misses


def test_priority():
    rng = Random(8724)
    for _ in range(80):
        trace = list(TRACE)
        for _ in range(8):
            x = rng.sample(range(5), 3)
            trace.append((x, rng.sample(x, rng.randrange(4))))
        for w, b, u in ((1, 0, 0), (2, 3, 1), (8, 1, 2), (32, 0, 1)):
            result = priority_curve(trace, w, b, u)
            assert result == tuple(literal(trace, c, w, b, u) for c in range(6))
            if not b and not u:
                assert result == stack_curve(trace)


def test_random_curve():
    orders = list(permutations(range(5)))
    costs = random_curve(TRACE)
    assert costs == tuple(Fraction(sum(literal(TRACE, p, order=o) for o in orders), len(orders))
                          for p in range(6))
    assert random_curve([([5], [])]) == (1,)


def test_allocation():
    data = np.array([[[6, 5, 5], [8, 4, 2]], [[4, 2, 2], [7, 5, 4]]])
    full = data.sum(0)
    for budget in range(5):
        plan = allocate(full, budget)
        optimum = min(sum(full[i, c] for i, c in enumerate(s))
                      for s in product(range(3), repeat=2) if sum(s) == budget)
        assert full[np.arange(2), plan].sum() == greedy_cost(full, budget) == optimum
    stats = compare(data, 1, True)
    assert stats["cross_fit"] == sum(stats["per_group"])+stats["flat"]
    with pytest.raises(ValueError):
        greedy_cost(np.array([[5, 5, 2]]), 1)
    with pytest.raises(ValueError):
        priority_curve([], 0, 1, 2)



def test_credit_tables_match_replays():
    """Both capacity solvers agree on the common verifier lists and tables."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    results = root/"benchmarks/results"
    curve = json.loads((results/"pin_curve.json").read_text())
    fits = json.loads((results/"pin_priority.json").read_text())
    paper = (root/"docs/paper/credit_capacity.tex").read_text()
    clean = "".join(paper.split())

    def check_row(label, values):
        cells = "&".join([label, *(f"{v:,}" for v in values)]) + r"\\"
        assert clean.count(cells) == 1, cells

    for name, policy, label in (("online", "recency", "Recency"), ("opt", "offline", "Offline")):
        loss = curve["curves"][name]["loss"]
        flat = fits["generation"]["policies"][policy]["curve"]
        assert loss[:len(flat)] == flat
        check_row(label, [loss[i] for i in [0, 6, 12, 24, 32, 48, -1]])
    assert fits["policies"]["weighted_32"] == [32, 1, 2]
    for schedule, text in (("generation", "Verifier"), ("passages", "Passages")):
        for key, label in (("recency", text+"&Recency"), ("weighted_32", "&Weighted")):
            record = fits[schedule]["policies"][key]["allocation"]
            check_row(label, [record[str(p)][k] for p in [6, 12, 24] for k in ["flat", "cross_fit"]])


def test_peak_overlap_characterizes_perfect_recovery():
    """An independent interval count verifies the free-eviction oracle."""
    from luckyroute.pin_curve import offline_curve
    rng = Random(4003)
    for _ in range(70):
        trace, seen = [], {}
        overlap = np.zeros(28, dtype=int)
        ever = missed = 0
        for t in range(len(overlap)):
            x = rng.sample(range(12), rng.randrange(6))
            paid = {i for i in x if rng.random() < .32}
            trace.append((x, paid))
            for i in x:
                if i not in paid:
                    missed += 1
                    if i not in seen:
                        continue
                    overlap[seen[i]:t] += 1
                    ever += 1
                seen[i] = t
        curve = offline_curve(trace)
        assert curve[-1] == missed-ever
        assert curve.index(curve[-1]) == overlap.max()
