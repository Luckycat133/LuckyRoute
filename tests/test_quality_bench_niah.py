"""Tests for long-context NIAH generation and CLI flags in quality_bench.py."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.quality_bench import build_niah_cases  # noqa: E402


def test_build_niah_cases_backwards_compat() -> None:
    cases = build_niah_cases([8192, 16384])
    assert len(cases) == 2
    assert [c["id"] for c in cases] == ["niah_8k_d55", "niah_16k_d55"]
    assert cases[0]["needle_code"] != cases[1]["needle_code"]


def test_build_niah_cases_multi_depth_up_to_1m() -> None:
    lengths = [65536, 131072, 1048576]
    depths = [0.25, 0.75]
    t0 = time.perf_counter()
    cases = build_niah_cases(lengths, depths=depths)
    elapsed = time.perf_counter() - t0

    assert len(cases) == 6
    assert elapsed < 2.0, f"build_niah_cases took too long: {elapsed:.2f}s"

    codes = [c["needle_code"] for c in cases]
    assert len(set(codes)) == 6, "Expected unique needles per (length, depth) case"

    ids = [c["id"] for c in cases]
    assert ids == [
        "niah_64k_d25",
        "niah_64k_d75",
        "niah_128k_d25",
        "niah_128k_d75",
        "niah_1m_d25",
        "niah_1m_d75",
    ]

    for case in cases:
        needle = case["needle_code"]
        prompt = case["prompt"]
        assert needle in prompt
        offset = prompt.index(needle)
        ratio = offset / max(len(prompt), 1)
        expected_depth = case["depth"]
        assert abs(ratio - expected_depth) < 0.05, (
            f"{case['id']} needle offset ratio {ratio:.3f} far from depth {expected_depth}"
        )


def test_quality_bench_cli_help_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "quality_bench.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for flag in (
        "--niah-lengths",
        "--niah-depths",
        "--model-dir",
        "--paged-ssd-cache-dir",
        "--out-prefix",
        "--timeout",
    ):
        assert flag in out, f"Missing CLI flag {flag} in --help"
