"""Unit tests for scripts/format_live_e2e_table.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.format_live_e2e_table import (  # noqa: E402
    escape_latex,
    format_latex_table,
    format_markdown_summary,
)

REAL_JSON = REPO_ROOT / "benchmarks" / "results" / "vnext_e2e_m2ultra.json"


def _make_synthetic_5mode_report() -> dict:
    modes_spec = [
        ("stock_omlx_089", 14.5, 19500.0, 86.0, 420000.0, {"OMLX_HOTROUTE_PROFILE": "off"}),
        ("lossless_kernels_only", 17.0, 17200.0, 89.2, 360000.0, {"OMLX_HOTROUTE_PROFILE": "off", "OMLX_V41_PREFETCH_DEPTH": "1"}),
        ("kernels_plus_luckyroute_calibrated", 39.7, 17500.0, 93.0, 210000.0, {"OMLX_HOTROUTE_PROFILE": "lucky_pareto_v4"}),
        ("kernels_plus_luckyroute_entropy_clique", 33.6, 16500.0, 93.1, 215000.0, {"OMLX_HOTROUTE_ENTROPY_GATE": "1", "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1"}),
        ("kernels_plus_luckyroute_zero_shot_online", 22.4, 18100.0, 91.2, 290000.0, {"OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1"}),
    ]
    modes = {}
    for name, tps, ttft, hit, ssd, env in modes_spec:
        modes[name] = {
            "mode": name,
            "env_overrides": env,
            "prompts": {
                "coding_algorithm": {"completion_tokens": 220, "measured": True},
                "code_edit_burst": {"completion_tokens": 240, "measured": True},
                "reasoning_systems": {"completion_tokens": 220, "measured": True},
                "prefix_cached_query": {"completion_tokens": 96, "measured": True},
            },
            "summary": {
                "n_measured_prompts": 4,
                "mean_tok_s": tps,
                "mean_ttft_ms": ttft,
                "mean_moe_hit_pct": hit,
                "total_ssd_mb_read": ssd,
            },
        }
    return {
        "manifest": {
            "timestamp_utc": "2026-12-26T20:00:00Z",
            "port": 18011,
            "hardware": {"cpu_brand": "Apple M2 Ultra", "memory_bytes": 206158430208},
            "repos": {
                "luckyroute": {"commit": "abcdef1"},
                "stock_omlx": {"commit": "1234567"},
                "optimized_kernels_omlx": {"status": "installed_package"},
            },
        },
        "models": {
            "DeepSeek-V4.1-Flash-1214": {
                "modes": modes,
            }
        },
    }


def test_real_vnext_e2e_m2ultra_markdown_and_latex() -> None:
    report = json.loads(REAL_JSON.read_text(encoding="utf-8"))
    md = format_markdown_summary(report)
    tex = format_latex_table(report)

    assert "DeepSeek-V4.1-Flash-1214" in md
    assert "kernels_plus_luckyroute_calibrated" in md
    assert "2.34x" in md  # 39.725 / 16.975

    assert r"\begin{table*}[t]" in tex
    assert r"\bottomrule" in tex
    assert "2.34$\\times$" in tex
    assert "lucky_pareto_v4" in tex or "profile=" in tex


def test_synthetic_5mode_fullstack_formatting() -> None:
    report = _make_synthetic_5mode_report()
    md = format_markdown_summary(report)
    tex = format_latex_table(report)

    for mode_name in (
        "stock_omlx_089",
        "lossless_kernels_only",
        "kernels_plus_luckyroute_calibrated",
        "kernels_plus_luckyroute_entropy_clique",
        "kernels_plus_luckyroute_zero_shot_online",
    ):
        assert mode_name in md

    # Speedup relative to lossless_kernels_only (17.0): 39.7 / 17.0 = 2.34x
    assert "2.34x" in md
    assert "2.34$\\times$" in tex
    # SSD MB/tok for calibrated: 210000 / 776 = 270.6
    assert "270.6" in md
    assert "270.6" in tex


def test_escape_latex_escapes_special_chars() -> None:
    escaped = escape_latex("a_b & c%d $e #f {g} ~h ^i")
    assert r"\textbackslash{}" not in escaped
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
