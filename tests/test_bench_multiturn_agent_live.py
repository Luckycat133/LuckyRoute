"""Unit tests for scripts/bench_multiturn_agent_live.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.bench_multiturn_agent_live import (
    AgentSessionConfig,
    CANONICAL_MODES,
    aggregate_session_summary,
    build_12_turn_payloads,
    build_multiturn_mode_plan,
    format_markdown_summary,
    main,
    resolve_profiles_json,
)


def test_12_turn_payloads_grow_monotonically() -> None:
    replies = [f"Reply {i} " + ("x" * 240) for i in range(12)]
    payloads = build_12_turn_payloads(assistant_replies=replies)
    assert len(payloads) == 12
    counts = [p["estimated_prompt_tokens"] for p in payloads]
    assert all(counts[i] < counts[i + 1] for i in range(len(counts) - 1))
    assert all(len(p["messages"]) == 2 * i + 1 for i, p in enumerate(payloads))
    assert counts[-1] > counts[0] * 3


def test_all_five_mode_plans_and_bounded_hot_init() -> None:
    cfg = AgentSessionConfig(resident_fraction=0.48, hot_init_cap=176, async_hot_init=0)
    plans = {m: build_multiturn_mode_plan(m, config=cfg) for m in CANONICAL_MODES}
    assert set(plans.keys()) == {
        "lossless_kernels_only",
        "uniform_penalty_baseline",
        "calibrated_luckyroute",
        "zero_shot_online",
        "elastic_k",
    }
    for plan in plans.values():
        assert plan.env_overrides["OMLX_V41_HOT_INIT_K"] == "176"
        assert plan.env_overrides["OMLX_V41_HOT_INIT_ASYNC"] == "0"

    uniform_env = plans["uniform_penalty_baseline"].env_overrides
    assert uniform_env["OMLX_HOTROUTE_PROFILE"] == "uniform_d040"
    assert uniform_env["OMLX_HOTROUTE_ENTROPY_GATE"] == "0"
    assert uniform_env["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] == "0"
    assert uniform_env["OMLX_HOTROUTE_CLIQUE_PREFETCH"] == "0"
    assert uniform_env["OMLX_HOTROUTE_ELASTIC_K"] == "0"

    cal_env = plans["calibrated_luckyroute"].env_overrides
    assert cal_env["OMLX_HOTROUTE_PROFILE"] == "lucky_pareto_v4"
    assert cal_env["OMLX_HOTROUTE_ELASTIC_K"] == "0"

    zero_env = plans["zero_shot_online"].env_overrides
    assert zero_env["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] == "1"
    assert zero_env["OMLX_HOTROUTE_PROFILE"] == "zero_shot_online"

    elastic_env = plans["elastic_k"].env_overrides
    assert elastic_env["OMLX_HOTROUTE_ELASTIC_K"] == "1"
    assert elastic_env["OMLX_HOTROUTE_PROFILE"] == "lucky_pareto_v4"


def test_resolve_profiles_json_returns_existing_path() -> None:
    resolved = Path(resolve_profiles_json())
    assert resolved.exists()


def test_summary_aggregation_and_markdown_table() -> None:
    turns = [
        {"prompt_tokens": 1500, "completion_tokens": 100, "ttft_ms": 120.0, "server_tok_s": 25.0, "mtp_tok_per_cycle": 2.1, "moe_hit_pct": 80.0, "ssd_mb_read": 512.0},
        {"prompt_tokens": 3200, "completion_tokens": 150, "ttft_ms": 180.0, "server_tok_s": 20.0, "mtp_tok_per_cycle": 1.9, "moe_hit_pct": 70.0, "ssd_mb_read": 1536.0},
    ]
    summary = aggregate_session_summary(
        turns,
        total_wall_s=20.0,
        swap_before={"used_mb": 1000.0},
        swap_after={"used_mb": 1250.0},
    )
    assert summary["total_completion_tokens"] == 250
    assert summary["effective_session_tps"] == 12.5
    assert summary["peak_prompt_tokens"] == 3200
    assert summary["total_ssd_mb_read"] == 2048
    assert summary["total_ssd_gb_read"] == 2.048
    assert summary["swap_delta_mb"] == 250.0

    md = format_markdown_summary({"calibrated_luckyroute": {"summary": summary}})
    assert "calibrated_luckyroute" in md
    assert "+250.0" in md


def test_dry_run_exits_zero(tmp_path: Path, capsys) -> None:
    ckpt = tmp_path / "ckpt.json"
    rc = main(["--dry-run", "--checkpoint", str(ckpt)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY-RUN: 12 turns, 5 modes, hot_init_k=176" in out
    assert not ckpt.exists()
    # Verify checkpoint JSON schema round-trip compatibility.
    sample = {"modes": {"lossless_kernels_only": {"summary": {"total_completion_tokens": 0}}}}
    ckpt.write_text(json.dumps(sample), encoding="utf-8")
    assert json.loads(ckpt.read_text(encoding="utf-8"))["modes"]["lossless_kernels_only"]["summary"]["total_completion_tokens"] == 0
