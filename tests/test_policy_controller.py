"""CPU-only fixtures. None of these rates or logits come from model runs."""

import hashlib
import itertools
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from luckyroute.policy_controller import Limits, Policy, PolicyController, Rates


def digest(labels):
    return hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros(2048, np.int32)
        self.exact = Policy("local", "fixture", "code", (4, 3, 2), (0, 0, 0), (1, 1, 1), 1, 2, 0)
        self.prior = replace(
            self.exact, host="other", caps=(8, 8, 8), deltas=(0.5, 0.4, 0.8),
            draft_len=8, prefetch_cap=8,
        )
        self.bounds = Limits(
            8, (10, 20, 30), 160, (0.25, 0.75, 1), 2, digest(self.labels), 0.21, 0.61,
            max_draft=4, max_age_steps=2, cooldown_steps=2, windows=2,
        )
        self.controller = PolicyController(self.exact, self.bounds)
        self.good = Rates(12, 0.8)
        self.p = np.tile(np.log([0.8, 0.2]), (2048, 1))
        self.q = np.tile(np.log([0.5, 0.5]), (2048, 1))

    def stage(self, trial, **overrides):
        args = dict(measured_on="local", incumbent=Rates(10, 0.8), candidate=self.good,
                    chunks=[(self.p, self.q, self.labels)])
        args.update(overrides)
        return self.controller.stage(trial, **args)

    def promote(self):
        trial = self.controller.nominate(self.prior)
        self.assertFalse(self.stage(trial).failures)
        return self.controller.begin_step(1)

    def test_projection_is_greatest_safe_minorant(self):
        grid = (0.0, 0.25, 0.5, 0.75, 1.0)
        for d in itertools.product(grid, repeat=3):
            proposed = self.controller.nominate(replace(self.prior, deltas=d)).candidate
            feasible = [x for x in itertools.combinations_with_replacement(grid, 3)
                        if all(a <= min(b, c) for a, b, c in zip(x, d, self.bounds.delta_ceiling))]
            self.assertEqual(proposed.deltas, tuple(map(max, zip(*feasible))))
            self.assertEqual((proposed.host, proposed.caps), ("local", self.exact.caps))
            self.assertEqual(proposed.rank0_scales, (0.85,) * 3)
            self.assertEqual((proposed.spec_anchor_scale, proposed.prefetch_cap, proposed.draft_len),
                             (0.85, 4, 4))

    def test_static_bounds_and_immutable_inputs(self):
        for change in (dict(deltas=[1, 2, 3]), dict(deltas=(0,)), dict(deltas=(0, 1, -1)),
                       dict(rank0_scales=(0, math.nan, 1)), dict(caps=(1, True, 1)),
                       dict(spec_anchor_scale=1.1), dict(draft_len=16), dict(prefetch_cap=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.prior, **change)
        for change in (dict(slot_bytes=(1, 2)), dict(max_rank0=math.inf), dict(min_gain=0),
                       dict(max_drop=1), dict(max_ppl_increase=math.nan), dict(windows=0),
                       dict(delta_ceiling=(1, 1, True)), dict(holdout_sha256="")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.bounds, **change)
        for rates in ((0, -1), (math.nan, 0.1), (1, True), (10, 1.1)):
            with self.assertRaises(ValueError):
                Rates(*rates)
        with self.assertRaisesRegex(ValueError, "budget"):
            PolicyController(self.exact, replace(self.bounds, resident_bytes=159))
        with self.assertRaises(ValueError):
            PolicyController(self.prior, self.bounds)
        for change in (dict(model="different"), dict(workload="chat"), dict(caps=(3, 4, 9))):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.controller.nominate(replace(self.prior, **change))

    def test_forward_kl_and_ppl_are_token_weighted(self):
        # KL(p||q) ~0.193 passes, KL(q||p) ~0.223 would fail.
        trial = self.controller.nominate(self.prior)
        report = self.stage(trial, chunks=[
            (self.p[:1], self.p[:1], self.labels[:1]),
            (self.p[1:] + 800, self.q[1:] - 900, self.labels[1:]),
        ])
        self.assertEqual(report.tokens, 2048)
        weight = 2047 / 2048
        self.assertAlmostEqual(report.kl, weight * (0.8 * math.log(1.6) + 0.2 * math.log(0.4)))
        self.assertAlmostEqual(report.ppl_increase, 1.6 ** weight - 1)
        self.assertFalse(report.failures)
        self.assertEqual(trial.incumbent.policy, self.exact)
        with self.assertRaises(RuntimeError):
            self.stage(trial)
        self.assertEqual(self.controller.begin_step(1).policy, trial.candidate)

    def test_gate_reports_each_rejection_and_never_swaps(self):
        for probability, rates, reasons in (
            (0.49, self.good, ("ppl",)),
            (0.999, self.good, ("kl",)),
            (0.4, Rates(10, 0.7), ("kl", "ppl", "throughput", "acceptance")),
        ):
            q = np.tile(np.log([probability, 1 - probability]), (2048, 1))
            trial = self.controller.nominate(self.prior)
            self.assertEqual(self.stage(trial, chunks=[(self.p, q, self.labels)],
                                        candidate=rates).failures, reasons)
        self.assertEqual(self.controller.begin_step(1).policy, self.exact)

    def test_replay_matches_probabilities_without_mutating_inputs(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 7, size=2051, dtype=np.uint32)
        p, q = rng.dirichlet(np.ones(7), size=(2, len(y)))
        self.controller = PolicyController(self.exact, replace(
            self.bounds, vocab_size=7, holdout_sha256=digest(y),
        ))
        a, b = np.log(p), np.log(q)
        a.flags.writeable = b.flags.writeable = False
        report = self.stage(
            self.controller.nominate(self.prior),
            chunks=zip(np.array_split(a, 13), np.array_split(b, 13), np.array_split(y, 13)),
        )
        self.assertAlmostEqual(report.kl, np.sum(p * np.log(p / q)) / len(y), places=12)
        ratios = (p / q)[np.arange(len(y)), y]
        self.assertAlmostEqual(report.ppl_increase, np.exp(np.mean(np.log(ratios))) - 1, places=12)

    def test_labels_are_ordered_and_gate_thresholds_are_inclusive(self):
        y = np.arange(2048, dtype=np.int32) % 2
        self.controller = PolicyController(self.exact, replace(
            self.bounds, holdout_sha256=digest(y), max_kl=0, max_ppl_increase=0,
            min_gain=0.125, max_drop=0.25,
        ))
        current = self.controller.begin_step(1)
        trial = self.controller.nominate(self.prior)
        with self.assertRaisesRegex(ValueError, "order"):
            self.stage(trial, chunks=[(self.p, self.p, y[::-1])])
        report = self.stage(trial, chunks=[(self.p, self.p, y)],
                            incumbent=Rates(8, 0.5), candidate=Rates(9, 0.375))
        self.assertFalse(report.failures)
        self.assertEqual(current.policy, self.exact)
        active = self.controller.begin_step(2)
        self.assertEqual(active.policy, trial.candidate)
        self.assertFalse(self.controller.observe(active, 1, Rates(6.75, 0.375)))
        self.assertFalse(self.controller.observe(active, 2, None))

    def test_fail_closed_on_invalid_local_evidence(self):
        trial = self.controller.nominate(self.prior)
        p, q, y = self.p, self.q, self.labels
        for chunks in ([], [(p[:2047], q[:2047], y[:2047])], [(p, q, y + 1)],
                       [(p, q, y + 2)], [(p, q, y.astype(float))], [(p, q[:, :1], y)],
                       [(p, q[1:], y)], [(p, q * math.nan, y)], [(p, q + [-1000, 0], y)]):
            with self.assertRaises(ValueError):
                self.stage(trial, chunks=chunks)
        with self.assertRaises(ValueError):
            self.stage(trial, measured_on=self.prior.host)
        with self.assertRaises(ValueError):
            self.stage(trial, incumbent=Rates(0, 0.8))
        with self.assertRaises(TypeError):
            self.stage(trial, candidate=None)
        self.assertEqual(self.controller.begin_step(1).policy, self.exact)

    def test_stale_superseded_and_foreign_trials(self):
        old = self.controller.nominate(self.prior)
        latest = self.controller.nominate(self.prior)
        other = PolicyController(self.exact, self.bounds)
        for trial in (old, replace(latest), other.nominate(self.prior)):
            with self.assertRaises(RuntimeError):
                self.stage(trial)
        self.controller.begin_step(1)
        self.controller.begin_step(2)
        with self.assertRaises(RuntimeError):
            self.stage(latest)
        with self.assertRaises(ValueError):
            self.controller.begin_step(2)

    def test_concurrent_scoring_cannot_install_stale_work(self):
        trial = self.controller.nominate(self.prior)
        entered, resume = threading.Event(), threading.Event()

        def chunks():
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("controller held its lock while awaiting evidence")
            yield self.p, self.q, self.labels

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.stage, trial, chunks=chunks())
            self.assertTrue(entered.wait(5))
            fresh = self.controller.nominate(self.prior)
            resume.set()
            with self.assertRaises(RuntimeError):
                future.result(timeout=5)
        self.assertFalse(self.stage(fresh).failures)
        self.assertEqual(self.controller.begin_step(1).revision, 1)

    def test_rollback_latches_and_quarantine_uses_projected_policy(self):
        c = self.controller
        s = self.promote()
        self.assertFalse(c.observe(s, 1, None))
        self.assertFalse(c.observe(s, 2, self.good))
        self.assertFalse(c.observe(s, 3, Rates(0, 0.8)))
        with self.assertRaises(ValueError):
            c.observe(s, 3, self.good)
        self.assertTrue(c.observe(s, 4, Rates(12, 0.5)))
        self.assertTrue(c.observe(s, 5, self.good))
        back = c.begin_step(2)
        self.assertEqual((back.revision, back.policy), (2, self.exact))
        with self.assertRaises(RuntimeError):
            c.observe(s, 6, self.good)
        with self.assertRaises(ValueError):
            c.nominate(replace(self.prior, host="third", draft_len=15))
        c.begin_step(3)
        with self.assertRaises(ValueError):
            c.nominate(self.prior)
        c.begin_step(4)
        self.assertEqual(c.nominate(self.prior).candidate, s.policy)

    def test_slow_replay_cannot_cross_rollback_even_for_identical_candidate(self):
        c = self.controller
        first = self.promote()
        c.observe(first, 1, self.good)
        c.observe(first, 2, self.good)
        other = replace(self.prior, prefetch_cap=1)
        old = c.nominate(other)
        replacement = []

        def delayed():
            yield self.p, self.q, self.labels
            c.observe(first, 3, None)
            c.observe(first, 4, None)
            c.begin_step(2)
            replacement.append(c.nominate(other))

        with self.assertRaises(RuntimeError):
            self.stage(old, chunks=delayed(), incumbent=self.good, candidate=Rates(14, 0.8))
        fresh, = replacement
        self.assertEqual(fresh.candidate, old.candidate)
        self.assertNotEqual(fresh.incumbent.revision, old.incumbent.revision)
        self.assertFalse(self.stage(fresh).failures)
        self.assertEqual(c.begin_step(3).revision, 3)

    def test_protect_incumbent_and_recover_previous_revision(self):
        c = self.controller
        first = self.promote()
        next_policy = replace(self.prior, prefetch_cap=1)
        with self.assertRaises(RuntimeError):
            c.nominate(next_policy)
        for i in (1, 2):
            c.observe(first, i, self.good)
        self.assertEqual(self.stage(c.nominate(next_policy)).failures, ("incumbent",))

        def stage_faster():
            result = self.stage(c.nominate(next_policy), incumbent=self.good, candidate=Rates(14, 0.8))
            self.assertFalse(result.failures)

        stage_faster()
        c.observe(first, 3, None)  # Invalidates pending change before the boundary.
        self.assertIs(c.begin_step(2), first)
        c.observe(first, 4, self.good)
        c.observe(first, 5, self.good)
        stage_faster()
        second = c.begin_step(3)
        self.assertEqual(second.policy.prefetch_cap, 1)
        c.observe(second, 1, None)
        c.observe(second, 2, None)
        restored = c.begin_step(4)
        self.assertEqual((restored.policy, restored.revision), (first.policy, 3))
        with self.assertRaises(RuntimeError):
            c.observe(first, 6, self.good)
        c.observe(restored, 1, None)
        c.observe(restored, 2, None)
        self.assertEqual(c.begin_step(5).policy, self.exact)

    def test_max_silent_steps_validation_and_default(self):
        self.assertEqual(self.bounds.max_silent_steps, 256)
        for bad in (0, -1, True, False, 1.5, "256"):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                replace(self.bounds, max_silent_steps=bad)

    def test_silent_deadline_rolls_back_monitored_policy_and_clears_pending(self):
        self.controller = c = PolicyController(self.exact, replace(self.bounds, max_silent_steps=3))
        monitored = self.promote()
        for w in (1, 2):
            self.assertFalse(c.observe(monitored, w, self.good))
        self.assertIs(c.begin_step(2), monitored)
        self.assertIs(c.begin_step(3), monitored)
        pending = c.nominate(replace(self.prior, prefetch_cap=1))
        self.assertFalse(self.stage(pending, incumbent=self.good, candidate=Rates(14, .8)).failures)
        rolled = c.begin_step(4)
        self.assertEqual(rolled.policy, self.exact)
        self.assertIsNone(rolled.reference)
        for step in range(5, 10):
            self.assertIs(c.begin_step(step), rolled)

    def test_feedback_resets_silent_deadline_and_invalid_calls_do_not(self):
        self.controller = c = PolicyController(self.exact, replace(self.bounds, max_silent_steps=3))
        monitored = self.promote()
        self.assertIs(c.begin_step(2), monitored)
        self.assertFalse(c.observe(monitored, 1, self.good))
        self.assertIs(c.begin_step(3), monitored)
        self.assertIs(c.begin_step(4), monitored)
        with self.assertRaises(ValueError):
            c.observe(monitored, 1, self.good)
        with self.assertRaises(TypeError):
            c.observe(monitored, 2, "bad")
        with self.assertRaises(RuntimeError):
            c.observe(replace(monitored), 2, self.good)
        self.assertEqual(c.begin_step(5).policy, self.exact)
        with self.assertRaises(RuntimeError):
            c.observe(monitored, 2, self.good)

    def test_chained_tps_reference_never_ratchets_down(self):
        c = self.controller
        first = self.promote()
        for w in (1, 2):
            c.observe(first, w, self.good)
        trial = c.nominate(replace(self.prior, prefetch_cap=1))
        report = self.stage(trial, incumbent=Rates(11.5, 0.8), candidate=Rates(11.7, 0.8))
        self.assertFalse(report.failures)
        second = c.begin_step(2)
        self.assertEqual(second.policy, trial.candidate)
        self.assertEqual(second.reference.tps, 12.0)
        self.assertFalse(c.observe(second, 1, Rates(11.3, .8)))
        self.assertTrue(c.observe(second, 2, Rates(11.3, .8)))
        self.assertEqual(c.begin_step(3).policy, first.policy)
