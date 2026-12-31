"""Compare both boundary DPs with explicit recovery over every small composition."""
from itertools import product
from math import comb

import numpy as np
import pytest

from luckyroute.partition_effects import boundary_table, pair_extrema, partition_totals
from luckyroute.rejection_audit import recover


def generate(n, layers=3, k=3, experts=8):
    rng = np.random.default_rng(7021+n)
    hot = rng.random((layers, experts)) < .5
    scores = rng.uniform(size=(n, layers, experts))
    native = (-scores).argsort(axis=-1)[..., :k]
    proposed = (0.46*~hot-scores).argsort(axis=-1)[..., :k]
    key = np.take_along_axis(-scores, proposed, -1)
    return native, np.take_along_axis(proposed, key.argsort(axis=-1), -1), hot


def schedules(n):
    for bits in product([False, True], repeat=n-1):
        age = [0]
        for cut in bits:
            age.append(0 if cut else age[-1]+1)
        yield np.asarray(age)


def direct(native, proposal, hot, age):
    starts = np.flatnonzero(age == 0)
    parts = []
    requests = 0
    for a, b in zip(starts, np.r_[starts[1:], len(age)]):
        p = proposal[a:b]
        parts.append(recover(native[a:b], p, "prefix"))
        for layer, m in enumerate(hot):
            ids = np.unique(p[:, layer])
            requests += int((~m[ids]).sum())
    return np.concatenate(parts), requests


def replaced(original, result):
    return int((~(original[..., None] == result[..., None, :]).any(-1)).sum())


@pytest.mark.parametrize("n", [1, 2, 5, 6, 7, 9])
def test_all_partitions(n):
    native, first, hot = generate(n)
    table = boundary_table(native, first, hot, 4)
    ref_age = np.arange(n) % 4
    ref, _ = direct(native, first, hot, ref_age)
    costs = table.costs(ref_age)
    parts = {}
    for age in schedules(n):
        if max(age) >= 4:
            continue
        reset, loads = direct(native, first, hot, age)
        obs = [int((ref != reset).any(-1).sum()), replaced(ref, reset),
               replaced(native, reset), loads]
        np.testing.assert_array_equal(costs[np.arange(n), age].sum(0), obs)
        for width in range(max(age)+1, 5):
            spec = (int((age == 0).sum()), int(width))
            parts.setdefault(spec, []).append((obs, reset))
    for left, rows in parts.items():
        scores, lists = map(np.stack, zip(*rows))
        groups, width = left
        result = partition_totals(costs[:, :width], groups)
        assert result == dict(paths=len(rows), identical=int((scores[:, 0] == 0).sum()),
                              minimum=scores.min(0).tolist(), maximum=scores.max(0).tolist(),
                              total=scores.sum(0).tolist())
        for right, others in parts.items():
            variants = np.stack([v for _, v in others])
            diff = (lists[:, None] != variants[None, :]).any(-1).sum((2, 3))
            assert pair_extrema(table, left, right) == (diff.min(), diff.max())


def test_path_counts_do_not_wrap():
    # 120 positions, 80 calls of length one or two. Choose 40 doubletons.
    count = comb(80, 40)
    assert count > 2**64
    costs = np.zeros((120, 2, 2), np.uint8)
    costs[:, 1, 1] = 20
    totals = partition_totals(costs, 80)
    assert totals["paths"] == totals["identical"] == count
    assert totals["total"] == [0, 800*count]


def test_reject_invalid_state():
    native, first, hot = generate(5)
    table = boundary_table(native, first, hot, 3)
    for age in ([0, 1], [1]*5, [0, 2, 0, 0, 1], [0, 1, 2, 3, 0], [0]*4+[-1], [0.0]*5):
        with pytest.raises(ValueError):
            table.costs(age)
    for spec in ((1, 3), (6, 1), (5, 4), (2, False), (3, 0), 3):
        with pytest.raises(ValueError):
            pair_extrema(table, (2, 3), spec)
    for x, count in [(np.ones((5, 2, 1), int), 2), (np.ones((3, 1, 1)), 3),
                     (-np.ones((4, 2, 1), int), 3), (np.ones((3, 2), int), 3)]:
        with pytest.raises(ValueError):
            partition_totals(x, count)
    for mask in (hot[:, :-3], hot.astype(int), np.ones_like(hot), np.zeros_like(hot)):
        with pytest.raises(ValueError):
            boundary_table(native, first, mask, 3)

