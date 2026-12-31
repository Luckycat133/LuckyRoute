from __future__ import annotations

import math
import unittest

from scripts.summarize_verification import ARMS, VerificationError, summarize


def _make_row(idx: int, arm: str, rnd: int) -> dict:
    scale = {"unpenalized": 1.0, "uniform": 1.1, "single": 1.2, "prefix": 1.4, "full": 1.3}[arm]
    round_scale = 1.0 if rnd == 1 else 1.05
    tps = 10.0 * scale * round_scale + idx * 0.1
    sha = f"h{idx}" if (arm == "prefix" and rnd == 1 and idx < 2) or (arm == "unpenalized" and rnd == 2 and idx < 2) else f"{arm}_{rnd}_{idx}"
    return {
        "ttft_ms": 1000.0 + idx * 10.0,
        "total_s": 20.0 / round_scale,
        "prompt_tokens": 40 + idx,
        "completion_tokens": 100,
        "client_decode_tps": tps,
        "text_sha16": sha,
        "mtp_tokens": 100,
        "mtp_cycles": 40,
        "mtp_tok_per_cycle": 2.5,
        "mtp_accept_pct": 85.0,
        "moe_hits": 90,
        "moe_misses": 10,
        "ssd_mb_read": 500.0,
        "server_tokens": 100,
        "server_tok_s": tps,
        "measured": True,
    }


def _make_report() -> dict:
    runs = []
    for rnd, order in ((1, ARMS), (2, reversed(ARMS))):
        for arm in order:
            prompts = {"warmup": {"measured": False, "completion_tokens": 16}}
            for i in range(8):
                prompts[f"p{i}"] = _make_row(i, arm, rnd)
            runs.append({
                "mode": arm, "round": rnd, "profile_verified": True,
                "swap_delta_mb": 12.0 if rnd == 1 else -4.0, "prompts": prompts,
            })
    return {
        "manifest": {
            "model": "DeepSeek-V4.1", "rounds": 2, "arms": list(ARMS),
            "common_env": {"OMLX_V41_PREFETCH_MODE": "off"},
        },
        "runs": runs,
    }


class SummarizeVerificationTests(unittest.TestCase):
    def test_ratios_paired_hashes_and_metrics(self) -> None:
        rep = _make_report()
        s1, s2 = summarize(rep), summarize(rep)
        self.assertEqual(s1, s2)
        prefix = s1["arms"]["prefix"]
        self.assertEqual(prefix["total_output_tokens"], 1600)
        self.assertAlmostEqual(prefix["total_wall_s"], 160.0 + 160.0 / 1.05)
        self.assertAlmostEqual(prefix["mean_hit_pct"], 90.0)
        self.assertAlmostEqual(prefix["logical_decimal_mb_per_token"], 5.0)
        self.assertEqual(prefix["swap_delta_sum_mb"], 8.0)
        self.assertEqual(prefix["swap_delta_max_mb"], 12.0)
        self.assertIn("1", prefix["by_round_server_tok_s"])
        pair = s1["pairs"]["prefix_vs_unpenalized"]
        self.assertGreater(pair["paired_geom_tps_ratio"], 1.3)
        lo, hi = pair["prompt_cluster_bootstrap_95_ci"]
        self.assertLessEqual(lo, pair["paired_geom_tps_ratio"])
        self.assertLessEqual(pair["paired_geom_tps_ratio"], hi)
        # Same hash on p0, p1 exists, but in opposite rounds so paired count is 0.
        self.assertEqual(s1["shared_text_hash_counts"]["unpenalized__prefix"], 0)

    def test_validation_and_round_order(self) -> None:
        rep = _make_report()
        rep["manifest"]["common_env"]["OMLX_V41_PREFETCH_MODE"] = "on"
        with self.assertRaises(VerificationError):
            summarize(rep)

        rep = _make_report()
        rep["runs"][0]["profile_verified"] = 1  # non-bool truthy
        with self.assertRaises(VerificationError):
            summarize(rep)

        rep = _make_report()
        rep["runs"][0]["prompts"]["p0"]["moe_misses"] = 0
        with self.assertRaises(VerificationError):
            summarize(rep)

        rep = _make_report()
        rep["runs"][-1]["prompts"]["p1"]["server_tok_s"] = math.nan
        with self.assertRaises(VerificationError):
            summarize(rep)

        rep = _make_report()
        rep["runs"][-1], rep["runs"][-2] = rep["runs"][-2], rep["runs"][-1]
        with self.assertRaises(VerificationError):
            summarize(rep)


if __name__ == "__main__":
    unittest.main()
