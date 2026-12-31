"""CPU-only numerical checks and regression tests for the archived evidence."""
import hashlib
import io
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts import audit_paper_results as audit


def score(outcomes, truncated=0):
    return {"total": len(outcomes), "passed": sum(outcomes), "truncated": truncated, "outcomes": outcomes}


class StatisticsTests(unittest.TestCase):
    def test_exact_conditional_tails(self):
        self.assertEqual(audit.mcnemar(0, 0), 1)
        self.assertEqual(audit.mcnemar(0, 6), 2 / 64)
        self.assertEqual(audit.mcnemar(7, 1), 18 / 256)
        self.assertEqual(audit.mcnemar(1, 7), 18 / 256)
        self.assertEqual(audit.mcnemar(5, 5), 1)

    def test_clopper_pearson_against_beta_quantiles(self):
        # Independently evaluated Beta(k, n-k+1) and Beta(k+1, n-k) quantiles.
        for k, n, lower, upper in [
            (0, 4, 0, 1 - 0.0125 ** 0.25),
            (1, 1, 0.0125, 1),
            (3, 40, 0.012085734348431, 0.223751011367216),
            (6, 468, 0.004022511942510, 0.030099713478752),
            (250, 500, 0.449038666688529, 0.550961333311471),
        ]:
            with self.subTest(k=k, n=n):
                lo, hi = audit.cp_975(k, n)
                self.assertAlmostEqual(lo, lower, places=12)
                self.assertAlmostEqual(hi, upper, places=12)

    def test_paired_interval_uses_discordant_event_rates(self):
        a = audit.paired_counts(40, 38, 37, 1, 2)
        b = audit.paired_counts(40, 12, 11, 1, 2)
        reverse = audit.paired_counts(40, 37, 38, 2, 1)
        self.assertEqual(a["bonferroni_cp95_pp"], b["bonferroni_cp95_pp"])
        lo, hi = a["bonferroni_cp95_pp"]
        self.assertEqual(reverse["bonferroni_cp95_pp"], [-hi, -lo])
        self.assertEqual(a["delta_pp"], -2.5)
        self.assertLess(audit.paired_counts(4, 4, 4, 0, 0)["bonferroni_cp95_pp"][0], -66)

    def test_invalid_counts_and_ordinal_alignment_fail(self):
        for args in [(1, 0), (-1, 5), (1, True), (0, 0), (2.0, 3)]:
            with self.assertRaises(ValueError):
                audit.cp_975(*args)
        with self.assertRaises(ValueError):
            audit.paired_counts(3, 3, 3, 1, 1)
        good = score([True, False])
        for bad in (score([True]), score([1, 0]), dict(good, passed=0), dict(good, truncated=3)):
            with self.assertRaises(ValueError):
                audit.paired_task(good, bad)
        with self.assertRaises(ValueError):
            audit.paired_task(good, good, drop=2)

    def test_subset_keeps_original_indices_and_drops_unobservable_counts(self):
        b = score([True, True, False, True], truncated=2)
        c = score([False, True, True, False], truncated=1)
        row = audit.paired_task(b, c, drop=1)
        self.assertEqual(row["win_indices"], [2])
        self.assertEqual(row["loss_indices"], [3])
        self.assertIsNone(row["truncated"])

    def test_retrieval_needs_matching_case_identity(self):
        case = {"id": "probe", "prompt_tok": 9, "passed": False, "finish_reason": "length"}
        row = {"total": 1, "passed": 0, "cases": [case]}
        self.assertEqual(audit.paired_task(row, row)["truncated_cases"]["candidate"], ["probe"])
        for change in ({"id": "other"}, {"prompt_tok": 8}, {"finish_reason": "unknown"}):
            with self.assertRaises(ValueError):
                audit.paired_task(row, dict(row, cases=[dict(case, **change)]))


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.build_report()

    def test_snapshot_and_hashes_are_reproducible(self):
        text = audit.render(self.data)
        self.assertEqual(text, (audit.ROOT / audit.SNAPSHOT).read_text(encoding="utf-8"))
        self.assertNotIn("/Users/", text)
        self.assertNotIn("/Volumes/", text)
        for name, digest in self.data["source_sha256"].items():
            self.assertFalse(Path(name).is_absolute())
            self.assertNotIn("..", Path(name).parts)
            self.assertEqual(hashlib.sha256((audit.ROOT / name).read_bytes()).hexdigest(), digest)

    def test_check_detects_drift_without_overwriting_snapshot(self):
        changed = dict(self.data, scope="changed")
        with patch.object(audit, "build_report", return_value=changed), patch.object(Path, "write_bytes") as write:
            with patch("sys.stderr", new_callable=io.StringIO) as stream:
                self.assertEqual(audit.main(["--check"]), 1)
            self.assertIn("stale", stream.getvalue())
            write.assert_not_called()

    def test_full_policy_pool_excludes_repeat_and_balanced_arms(self):
        model = self.data["quality"][audit.DEEPSEEK]
        pooled = model["full_pool"]
        self.assertEqual(pooled["composition"], {
            "humaneval": 164, "gsm8k": 100, "niah": 4, "mbpp_plus": 100, "math500": 100,
        })
        self.assertEqual([pooled[k] for k in ("n", "baseline_passed", "candidate_passed", "wins", "losses")],
                         [468, 440, 438, 6, 8])
        self.assertEqual(pooled["truncated"], {"baseline": 10, "candidate": 15})
        self.assertEqual(pooled["mcnemar_two_sided_p"], 0.79052734375)
        self.assertEqual(pooled["bonferroni_cp95_pp"], [-3.19816562, 2.36039567])
        self.assertTrue(model["full"][0]["changed_fingerprints"])
        self.assertFalse(model["full"][1]["changed_fingerprints"])
        he = model["full"][0]["tasks"]["humaneval"]
        self.assertEqual(he["win_indices"], [39, 91])
        self.assertEqual(he["loss_indices"], [47, 76, 116, 163])
        self.assertEqual(he["archived_mean_tps"], {"baseline": 20.63, "candidate": 54.83})

    def test_external_sensitivity_and_repeat_are_separate(self):
        models = self.data["quality"]["external"]
        first, repeat = models["Qwen4-35B-A3B"]
        self.assertEqual(first["tasks"]["humaneval"]["candidate_passed"], 34)
        self.assertEqual(repeat["tasks"]["humaneval"]["candidate_passed"], 37)
        self.assertNotIn("gsm8k", repeat["tasks"])
        for groups in models.values():
            for group in groups:
                for row in group["tasks"].values():
                    sub = row["exclude_first_six"]
                    self.assertEqual(sub["n"], 34)
                    self.assertIsNone(sub["truncated"])
                    for key in ("win_indices", "loss_indices"):
                        self.assertEqual(sub[key], [i for i in row[key] if i >= 6])

    def test_speed_uses_all_requests_and_retains_other_batches(self):
        groups = self.data["warm_speed"]["batches"]
        batch = groups["benchmarks/results/speed_summary_20261225_162515.json"]
        full = batch["E16b_hyst_d7"]
        self.assertEqual(full["mean_server_tps"], 56.9)
        self.assertEqual(full["mean_logical_read_mb"], 11283.533333)
        self.assertEqual(full["logical_read_baseline_over_candidate"], 5.190496)
        trellis = groups["benchmarks/results/speed_summary_20261225_195504.json"]["B1_ds_oq2h_omlx"]
        self.assertNotIn("baseline_entry", trellis)
        self.assertGreater(trellis["mean_logical_read_mb"], 4400)
        self.assertEqual([p["logical_read_mb"][-1] for p in trellis["prompts"]], [0, 0])
        bad = deepcopy(full)
        bad["prompts"][0]["prompt_tokens"] += 1
        with self.assertRaises(ValueError):
            audit.warm_comparison(full, bad)

    def test_long_context_retry_is_a_cached_request(self):
        ctx = self.data["long_context"]
        self.assertEqual(len(ctx["tiers"]), 7)
        self.assertIsNone(ctx["cold_full_prefill_s"])
        first, last = ctx["tiers"][0], ctx["tiers"][-1]
        self.assertNotEqual(first["source"], last["source"])
        self.assertEqual(last["baseline"]["suffix_tokens"], [6532, 24, 24])
        self.assertEqual(last["balanced"]["suffix_tokens"], [2, 2, 2])
        self.assertEqual(last["baseline"]["prompt_tokens"], 973188)
        self.assertEqual(last["baseline"]["mean_expert_hit_pct"], 94.366667)

    def test_bad_cache_counter_or_client_fallback_fails(self):
        path = "m2ultra_speedbench_1m_tier_20261227_171810"
        _, doc = audit.Archive(audit.ROOT).result(path)
        for change in ({"cached_tokens": 0}, {"tps_source": "client_fallback"}, {"ssd_mb": float("nan")}):
            tier = deepcopy(doc["E0_stock"]["tiers"]["ctx_1m_cached"])
            tier["repeats"][1].update(change)
            with self.assertRaises(ValueError):
                audit.repeats(tier, 3, cached=True)

    def test_session_wall_includes_time_outside_turns(self):
        modes = self.data["multiturn"]["modes"]
        self.assertEqual(modes["calibrated_luckyroute"]["sum_turn_s"], 584.509)
        for row in modes.values():
            self.assertEqual(row["total_output_tokens"], 2420)
            self.assertGreater(row["session_wall_s"], row["sum_turn_s"])
            self.assertAlmostEqual(row["session_tps"], 2420 / row["session_wall_s"], places=6)

    def test_distinct_mask_and_offload_metrics_and_missing_kl(self):
        ppl = self.data["perplexity"]
        self.assertEqual(ppl["deepseek_sweep"]["modes"]["exact"]["mask_miss_pct"], 10.712)
        self.assertEqual(ppl["deepseek_other_masks"]["modes"]["ExactBaseline"]["mask_miss_pct"], 20.644)
        qwen = ppl["external"]["models"]["Qwen4-35B-A3B"]
        self.assertLess(qwen["calibrated_luckyroute"]["offload_miss_pct"], 1.4)
        self.assertGreater(qwen["zero_shot_online"]["offload_miss_pct"], 4.6)
        self.assertIsNone(ppl["trellis"]["kl_exact_to_candidate_nats"])
        with self.assertRaises(KeyError):
            audit.ppl_row({"ppl": 2.0}, 2.0, sweep_point=True)


if __name__ == "__main__":
    unittest.main()
