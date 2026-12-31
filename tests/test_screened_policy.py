"""CPU tests for step-bound logical residents."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from luckyroute.policy_controller import Limits, Policy, PolicyController, Rates


def _digest(labels: np.ndarray) -> str:
    return hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()


class ScreenedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros(2048, np.int32)
        self.exact = Policy("local", "toy", "code", (2, 2), (0.0, 0.0), (0.5, 0.5), 0.5, 1, 0)
        self.prior = replace(
            self.exact, host="other", caps=(4, 4), deltas=(0.5, 0.5),
            draft_len=4, prefetch_cap=4, logical_residents=((0, 1, 2, 4), (1, 2, 3, 4)),
        )
        self.limits = Limits(
            5, (10, 10), 100, (0.75, 0.75), 2, _digest(self.labels), 0.5, 0.61,
            max_draft=4, max_prefetch=2, windows=2,
        )
        self.ctrl = PolicyController(self.exact, self.limits)
        self.p = np.tile(np.log([0.8, 0.2]), (2048, 1))
        self.q = np.tile(np.log([0.5, 0.5]), (2048, 1))
        self.source = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 0, 1]], dtype=np.int64)
        self.chunks = np.array([
            [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
            [[0, 0, 0, 1, 0], [0, 0, 1, 0, 0]],
        ], dtype=np.int64)

    def _stage(self, trial, **overrides):
        kw = dict(measured_on="local", incumbent=Rates(10.0, 0.8), candidate=Rates(12.0, 0.8),
                  chunks=[(self.p, self.q, self.labels)])
        kw.update(overrides)
        return self.ctrl.stage(trial, **kw)

    def test_nominate_ignores_prior_and_keeps_explicit_local_residents(self):
        trial = self.ctrl.nominate(self.prior)
        self.assertIsNone(trial.candidate.logical_residents)
        explicit = ((0, 2), (1, 3))
        trial2 = self.ctrl.nominate(self.prior, logical_residents=explicit)
        self.assertEqual(trial2.candidate.logical_residents, explicit)
        for bad in (((0, 2), (1, 5)), ((0, 0), (1, 2)), ((2, 0), (1, 3)), ((0, -1), (1, 2))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.ctrl.nominate(self.prior, logical_residents=bad)

    def test_nominate_screened_stage_apply_and_rollback(self):
        trial, meta = self.ctrl.nominate_screened(
            self.prior, self.source, self.chunks, source_blocks=2, local_blocks=2,
        )
        self.assertTrue(meta["admitted"])
        self.assertEqual(trial.candidate.caps, self.exact.caps)
        self.assertEqual(trial.candidate.logical_residents, ((0, 3), (1, 2)))
        self.assertIsNone(self.ctrl.begin_step(1).policy.logical_residents)
        self.assertFalse(self._stage(trial).failures)
        promoted = self.ctrl.begin_step(2)
        self.assertEqual(promoted.policy.logical_residents, trial.candidate.logical_residents)
        self.assertFalse(self.ctrl.observe(promoted, 1, Rates(1.0, 0.1)))
        self.assertTrue(self.ctrl.observe(promoted, 2, Rates(1.0, 0.1)))
        self.assertEqual(self.ctrl.begin_step(3).policy.logical_residents, self.exact.logical_residents)

    def test_tampering_and_negative_geometry_cases(self):
        with self.assertRaises(ValueError):
            replace(self.exact, logical_residents=((0, 1, 2), (0, 1)))
        with self.assertRaises(ValueError):
            self.ctrl.nominate_screened(
                self.prior, self.source, self.chunks[:, :, :3], source_blocks=2, local_blocks=2,
            )
        with self.assertRaises(ValueError):
            self.ctrl.nominate_screened(
                self.prior, self.source, self.chunks, source_blocks=0, local_blocks=2,
            )
        with self.assertRaises(ValueError):
            replace(self.prior, logical_residents=((0, 1, 3, 3), (1, 2, 3, 4)))
        with self.assertRaises(ValueError):
            self.ctrl.nominate(self.prior, logical_residents=([1, 2], [0, 1]))
        with self.assertRaises(ValueError):
            self.ctrl.nominate_screened(self.prior, self.source[:, :4], self.chunks[:, :, :4],
                                        source_blocks=2, local_blocks=2)

    def test_mismatched_ranks_use_local_counts(self):
        other = np.array([[0, 2, 2, 0, 0], [2, 0, 0, 2, 0]])
        trial, meta = self.ctrl.nominate_screened(
            self.prior, other, self.chunks, source_blocks=2, local_blocks=2)
        self.assertFalse(meta["admitted"])
        self.assertEqual(trial.candidate.logical_residents, ((0, 3), (1, 2)))

    def test_limit_and_mask_projection_for_tv(self):
        prior = replace(self.prior, max_gate_tv=.40, credit_paid=True, deltas=(0., 0.),
                        spec_anchor_scale=1., rank0_scales=(1., 1.))
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.ctrl.nominate(prior)
        with self.assertRaisesRegex(ValueError, "disabled"):
            PolicyController(self.exact, replace(self.limits, tv_ceiling=.2)).nominate(prior)
        ctrl = PolicyController(self.exact, replace(self.limits, tv_ceiling=.2, allow_credit_paid=True))
        trial, _ = ctrl.nominate_screened(prior, self.source, self.chunks, source_blocks=1, local_blocks=2)
        self.assertEqual(trial.candidate.max_gate_tv, .2)
        self.assertEqual(trial.candidate.caps, self.exact.caps)
        profile = trial.mass_profile()
        self.assertTrue(profile["causal_batch_union"] and profile["credit_paid"])
        self.assertEqual(profile["caps_resident_fraction"], .4)
        profile["logical_residents"][0].clear()
        self.assertEqual(len(trial.mass_profile()["logical_residents"][0]), 2)
        self.assertEqual(ctrl.begin_step(1).policy, self.exact)

    def test_reject_ambiguous_or_unsafe_tv(self):
        for t in (1., True, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(self.limits, tv_ceiling=t)
        with self.assertRaises(ValueError):
            replace(self.limits, allow_credit_paid=True)
        with self.assertRaises(ValueError):
            replace(self.exact, credit_paid=True)
        with self.assertRaises(ValueError):
            replace(self.prior, max_gate_tv=.4)
        prior = replace(self.exact, max_gate_tv=.1, spec_anchor_scale=1., rank0_scales=(1., 1.))
        with self.assertRaises(ValueError):
            PolicyController(prior, self.limits)
        with self.assertRaises(ValueError):
            replace(prior, credit_paid=1)
        with self.assertRaises(ValueError):
            self.ctrl.nominate(self.prior).mass_profile()

    def test_trial_profiles_match_benchmark_semantics(self):
        from scripts.bench_numeric import profiles, read_pilot

        blocks, tokens, _ = read_pilot()
        data = profiles(blocks, tokens)["profiles"]
        caps = tuple(data["mass"]["caps_050"])
        local = Policy("fixture", "DeepSeek-V4.1", "arithmetic", caps, (0.,)*40, (1.,)*40, 1., 7, 0)
        limits = Limits(384, (18800640,)*40, 18800640 * sum(caps), (0.,)*40,
                        129280, "a"*64, .1, .02, tv_ceiling=.3, allow_credit_paid=True)
        ctrl = PolicyController(local, limits)
        for name in ("mass", "paid", "fixed_mass", "fixed_token_mass"):
            want = data[name]
            ids = want.get("logical_residents")
            candidate = replace(local, max_gate_tv=want["max_gate_tv"], credit_paid=name == "paid")
            trial = ctrl.nominate(candidate, logical_residents=tuple(map(tuple, ids)) if ids else None)
            self.assertEqual(trial.mass_profile(), want)
        self.assertEqual(ctrl.begin_step(1).policy, local)
