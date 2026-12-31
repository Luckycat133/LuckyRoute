"""Audit the compact block replay against independent row selectors."""
from itertools import permutations

import numpy as np
import pytest

from luckyroute import subset_guard
from scripts import replay_subset_priority as replay


def test_permutation_numbers_and_key_ties():
    order = np.asarray(list(permutations(range(6))))
    scores = np.argsort(order, axis=1)
    np.testing.assert_array_equal(replay.pack_order(scores), np.arange(720))
    assert replay.pack_order(np.ones((1, 6))).item() == 719
    with pytest.raises(ValueError):
        replay.pack_order(np.full((3, 6), np.nan))


@pytest.mark.parametrize("threshold", [.07, .235, .53, .95])
def test_gate_orders_preserve_per_prefix_unions(threshold):
    rng = np.random.default_rng(701)
    for nresident in (6, 13, 24, 32):
        hot = rng.permutation(32) < nresident
        z = rng.uniform(-1, 1, (80, 32))
        g = rng.uniform(.01, 1., z.shape)
        g[1] = .5  # equal weights break ties by reverse key rank
        exact = np.argsort(-z, axis=1, kind="stable")[:, :6]
        spare_mask = np.broadcast_to(hot, z.shape).copy()
        np.put_along_axis(spare_mask, exact, False, axis=1)
        spare = np.argsort(np.where(spare_mask, -z, np.inf), axis=1, kind="stable")[:, :6]
        # eligibility requires six substitutes. In the sparse case using
        # prohibitively large costs for unavailable spares encodes the same constraint.
        scores = np.take_along_axis(g, spare, axis=1)
        scores[~np.take_along_axis(spare_mask, spare, axis=1)] = 1e6
        words = replay.eligibility(exact, g, hot, threshold, spare_scores=scores)
        orders = replay.pack_order(np.take_along_axis(g, exact, axis=1))
        ids = np.where(hot[exact], 0, exact + 1)
        policies = {
            "sorted_mass": (subset_guard.select_sorted, False),
            "sorted_frequency": (subset_guard.select_sorted, True),
            "rank": (subset_guard.select_subset, False),
            "frequency": (subset_guard.select_subset, True),
        }
        routes = {key: select(z, g, hot, 6, threshold, 8, frequency=flag)
                  for key, (select, flag) in policies.items()}
        for start in range(0, len(z), 8):
            b = slice(start, start+8)
            choices = replay.decisions(ids[b].tolist(), words[b].tolist(), orders[b].tolist())
            for end, (paid, _) in enumerate(choices, start+1):
                for name, selected in routes.items():
                    prefix = selected[start:end]
                    expected = sum(1 << int(i) for i in np.unique(prefix[~hot[prefix]]))
                    assert paid[name] == expected


def test_repeated_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        list(replay.decisions([[1, 1, 0, 0, 0, 0]], [1], [0]))
