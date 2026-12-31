"""Exhaustive small-instance unit tests for luckyroute.mixture_oracle."""

from __future__ import annotations

import itertools
import random
import unittest

import numpy as np

from luckyroute.mixture_oracle import gate_choices, minimum_union


def _popcount(mask: int) -> int:
    return mask.bit_count() if hasattr(int, "bit_count") else bin(mask).count("1")


def _brute_force_minimum_union(rows):
    if not rows:
        return 0
    best = None
    for choice in itertools.product(*rows):
        union_mask = 0
        for mask in choice:
            union_mask |= mask
        card = _popcount(union_mask)
        if best is None or card < best:
            best = card
    return best


def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


class MinimumUnionTests(unittest.TestCase):
    def test_empty_families_returns_zero_int(self):
        result = minimum_union([])
        self.assertEqual(result, 0)
        self.assertIs(type(result), int)

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            minimum_union([[]])

        with self.assertRaises(ValueError):
            minimum_union([[-1]])

        with self.assertRaises(ValueError):
            minimum_union([[1.0]])

        with self.assertRaises(ValueError):
            minimum_union([[True]])

        with self.assertRaises(ValueError):
            minimum_union([[False]])

        with self.assertRaises(ValueError):
            minimum_union([[1], []])

    def test_block_where_independent_row_minima_are_suboptimal(self):
        # Three distinct singleton choices lose to a shared pair.
        rows = [
            [1, 12],
            [2, 12],
            [16, 12],
        ]
        expected = _brute_force_minimum_union(rows)
        self.assertEqual(expected, 2)
        got = minimum_union(rows)
        self.assertEqual(got, expected)
        self.assertIs(type(got), int)

    def test_large_bitmask_ids_ge_384(self):
        mask_a = (1 << 384) | (1 << 400)
        mask_b = (1 << 400) | (1 << 512)
        mask_c = 1 << 384
        rows = [[mask_a, mask_b], [mask_c, mask_b]]
        got = minimum_union(rows)
        self.assertEqual(got, 2)
        self.assertIs(type(got), int)

    def test_generator_rows_and_duplicates_dominated_subsets(self):
        def gen_rows():
            # Row 0 contains duplicates (5, 5) and dominated superset (5 | 8 = 13)
            yield (mask for mask in (13, 5, 5, 7))
            # Row 1 contains duplicates and dominated superset
            yield (mask for mask in (6, 14, 6, 3))

        expected = _brute_force_minimum_union([
            [13, 5, 5, 7],
            [6, 14, 6, 3],
        ])
        got = minimum_union(gen_rows())
        self.assertEqual(got, expected)
        self.assertIs(type(got), int)

    def test_exhaustive_random_comparison_to_itertools_product(self):
        rng = random.Random(20261229)
        universe_masks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]
        for _ in range(80):
            num_rows = rng.randint(1, 4)
            rows = []
            for _ in range(num_rows):
                k = rng.randint(1, 5)
                base = [rng.choice(universe_masks) for _ in range(k)]
                # Inject duplicates and dominated supersets.
                extra = []
                for m in base:
                    extra.append(m)
                    if rng.random() < 0.5:
                        extra.append(m | (1 << rng.randint(0, 4)))
                rng.shuffle(extra)
                rows.append(extra)
            expected = _brute_force_minimum_union(rows)
            got = minimum_union(rows)
            self.assertEqual(got, expected)
            self.assertIs(type(got), int)


def test_gate_families_against_direct_normalization():
    rng = np.random.default_rng(724)
    for k in range(1, 7):
        scores = rng.uniform(.05, 2., size=(32, 18))
        hot = rng.random(18) < .35
        exact = rng.random(scores.shape).argsort(axis=1)[:, :k]
        tau = .38
        for spare in (None, rng.random(exact.shape)):
            families = gate_choices(exact, scores, hot, tau, spare_scores=spare)
            for i, (row, choices) in enumerate(zip(exact, families)):
                p = np.r_[scores[i, row], np.zeros(k)]
                p /= p.sum()
                possible = set()
                for omit in itertools.product([False, True], repeat=k):
                    if np.any(omit & hot[row]):
                        continue
                    keep = np.logical_not(omit)
                    missing = sum(omit)
                    if spare is None:
                        distance = p[:k][list(omit)].sum()
                    else:
                        q = np.r_[scores[i, row] * keep, spare[i, :missing], np.zeros(k-missing)]
                        distance = _tv_distance(p, q / q.sum())
                    if distance <= tau:
                        possible.add(sum(1 << int(e) for e in row[keep] if not hot[e]))
                minimal = {m for m in possible if not any(n != m and n & m == n for n in possible)}
                assert set(choices) == minimal


def test_empty_mass_and_support_boundary():
    row = np.array([[1, 2, 3]])
    hot = np.array([1, 1, 0, 0], dtype=bool)
    assert gate_choices(row, np.zeros((1, 4)), hot, .9) == [[12]]
    score = np.array([[0., 2., 1., 1.]])
    assert set(gate_choices(row, score, hot, .25)[0]) == {4, 8}
    assert gate_choices(row, score, hot, .249)[0] == [12]


def test_nonprefix_selection_and_restoration():
    from luckyroute.mixture_oracle import choices, eligibility, greedy_subset
    # Cold ID 0 has the larger biased key but just 10 percent of the mass.
    exact = np.array([[0, 1]])
    scores = np.array([[.1, .9, .05, .02]])
    hot = np.array([0, 0, 1, 1], dtype=bool)
    words = eligibility(exact, scores, hot, .2, spare_scores=scores[:, 2:])
    ranks = [1, 2]
    options = choices(ranks, words[0])
    assert greedy_subset(ranks, options, 0) == (2, 2)
    assert greedy_subset(ranks, options, 1) == (3, 0)
