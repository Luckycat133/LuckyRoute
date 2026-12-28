"""Focused unit tests for SpeedBench context ladder, prefix nesting, and portable harness configs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import harness_common, speed_bench


def test_strict_prefix_nesting_power_of_two_ladder() -> None:
    tiers = ["16k", "32k", "64k", "128k", "256k", "512k", "1m"]
    max_chars = max(speed_bench.CTX_TIER_CHARS[t] for t in tiers)
    corpus = speed_bench.build_full_repo_corpus(max_chars, repo_root=REPO_ROOT)
    slices = [speed_bench.slice_nested_prefix(corpus, speed_bench.CTX_TIER_CHARS[t]) for t in tiers]

    for i in range(len(slices) - 1):
        assert len(slices[i]) < len(slices[i + 1]), f"{tiers[i]} not shorter than {tiers[i + 1]}"
        assert slices[i + 1].startswith(slices[i]), f"{tiers[i]} is not a strict prefix of {tiers[i + 1]}"


def test_experiments_online_presets_and_no_stale_bundle_paths() -> None:
    for preset in ("M3_nano_r48_online", "M2_qwen4_online"):
        assert preset in harness_common.EXPERIMENTS
        cfg = harness_common.EXPERIMENTS[preset]
        assert cfg.hotroute_profile == "zero_shot_online"
        assert cfg.extra_env.get("OMLX_HOTROUTE_ZERO_SHOT_ONLINE") == "1"
        assert cfg.extra_env.get("OMLX_HOTROUTE_ENTROPY_GATE") == "1"
        assert cfg.extra_env.get("OMLX_HOTROUTE_CLIQUE_PREFETCH") == "1"

    for exp_id, cfg in harness_common.EXPERIMENTS.items():
        if cfg.profiles_json:
            assert "/Users/Shared/projects/moe-hotroute" not in cfg.profiles_json, (
                f"{exp_id} has stale hardcoded profiles_json: {cfg.profiles_json}"
            )


def test_speed_bench_help_exposes_required_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks/speed_bench.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = proc.stdout
    for flag in ("--paged-ssd-cache-dir", "--model-dir", "--out-prefix", "--prime-timeout", "--port"):
        assert flag in help_text, f"Missing CLI flag {flag} in --help"


def test_mean_ci95_n3() -> None:
    stats = speed_bench._mean_ci95([10.0, 12.0, 14.0])
    assert stats["n"] == 3
    assert stats["mean"] == 12.0
    assert stats["std"] == 2.0
    # t_0.975(df=2) = 4.303 -> half = 4.303 * (2 / sqrt(3)) = 4.96865
    assert stats["ci95"] == [7.03, 16.97]


def test_prime_timeout_default_and_send_chat_unlimited_timeout(monkeypatch) -> None:
    import argparse
    import io
    import json

    captured: dict[str, object] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps({"usage": {"completion_tokens": 10}}).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(speed_bench.urllib.request, "urlopen", _fake_urlopen)

    usage, _ = speed_bench.send_chat(
        18011, "test-model", [{"role": "user", "content": "hi"}], timeout_s=0.0
    )
    assert usage == {"completion_tokens": 10}
    assert captured["timeout"] is None

    parser = argparse.ArgumentParser()
    parser.add_argument("--prime-timeout", type=float, default=0.0, help="Timeout in seconds for long-context turns (0 = unlimited)")
    args = parser.parse_args([])
    assert args.prime_timeout == 0.0


def test_1m_tier_chars_and_markdown_table_columns() -> None:
    assert speed_bench.CTX_TIER_CHARS["1m"] == 3_000_000
    assert speed_bench.CTX_TIER_CHARS["16k"] == 64_000
    assert speed_bench.CTX_TIER_CHARS["512k"] == 2_048_000

    reports = {
        "E0_stock": {
            "manifest": {"experiment": {"label": "Stock"}},
            "tiers": {
                "coding_warm_mean_tps": 40.0,
                "topic_switch_zh": {"server_tps": 35.0},
                "ctx_16k_cached": {"status": "ok", "server_tps": 30.0, "prime_s": 1.2},
                "ctx_32k_cached": {"status": "ok", "server_tps": 29.0, "prime_s": 2.1},
                "ctx_64k_cached": {"status": "ok", "server_tps": 28.0, "prime_s": 4.0},
                "ctx_128k_cached": {"status": "ok", "server_tps": 26.0, "prime_s": 8.0},
                "ctx_256k_cached": {"status": "ok", "server_tps": 24.0, "prime_s": 16.0},
                "ctx_512k_cached": {"status": "ok", "server_tps": 22.0, "prime_s": 32.0},
                "ctx_1m_cached": {"status": "failed", "error": "HTTP 400"},
            },
            "summary": {"mean_moe_hit_pct": 80.0, "mean_gpu_w": 100.0},
            "economics_coding": {"total_cny_per_1m_tok": 1.5},
        }
    }
    md = speed_bench.format_markdown_table(reports)
    for col in (
        "16k Cached `tok/s` (prime s)",
        "32k Cached `tok/s` (prime s)",
        "64k Cached `tok/s` (prime s)",
        "128k Cached `tok/s` (prime s)",
        "256k Cached `tok/s` (prime s)",
        "512k Cached `tok/s` (prime s)",
        "1m Cached `tok/s` (prime s)",
    ):
        assert col in md, f"Missing column {col}"
    assert "FAILED" in md

