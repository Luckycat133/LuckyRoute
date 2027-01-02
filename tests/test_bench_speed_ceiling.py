"""Unit tests for scripts.bench_speed_ceiling."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import bench_speed_ceiling as bench


def test_build_child_env_strips_steer_profiles() -> None:
    env = bench.build_child_env(
        "omlx0810_accel",
        "zero_shot_online",
        extra_env={"OMLX_HOTROUTE_ONLINE_TARGET_MISS": "0.15"},
        base_env={"OMLX_STEER_PROFILES": "bad", "PATH": "/usr/bin"},
    )
    assert "OMLX_STEER_PROFILES" not in env
    assert env["OMLX_HOTROUTE_PROFILE"] == "zero_shot_online"
    assert env["OMLX_HOTROUTE_ONLINE_TARGET_MISS"] == "0.15"
    assert bench.OMLX_0810_PYTHONPATH in env["PYTHONPATH"]


def test_build_serve_command_v41_fast() -> None:
    cmd = bench.build_serve_command("v41_fast", Path("/models"), Path("/tmp/run"), port=18099)
    assert cmd[0] == str(bench.OMLX_PYTHON)
    assert cmd[1] == str(bench.OMLX_V41_FAST_LAUNCH)
    assert "serve" in cmd


def test_model_spec_ds_v41_r48() -> None:
    assert bench.MODEL_SPECS["ds_v41_r48"]["model_id"] == "DeepSeek-V4.1-Flash-1214"


def test_verify_model_loaded_strict() -> None:
    payload = {"data": [{"id": "Other-Model"}]}
    assert bench.verify_model_loaded(payload, "Jundot-GLM-5.3-Flash-oQ4e-mtp") is False
    payload["data"].append({"id": "Jundot-GLM-5.3-Flash-oQ4e-mtp"})
    assert bench.verify_model_loaded(payload, "Jundot-GLM-5.3-Flash-oQ4e-mtp") is True


def test_parse_log_metrics() -> None:
    log_txt = (
        "MoE offload: hit_rate=91.5% fetched=4.2 MB\n"
        "tokens/cycle=2.3 accept=7/9 (78.0%) timing[backbone=12.4ms mtp=3.1ms]\n"
        "Chat completion: 120 tokens in 2.82s (42.5 tok/s)\n"
    )
    m = bench.parse_log_metrics(log_txt)
    assert m["server_tok_s"] == 42.5
    assert m["mtp_tok_per_cycle"] == 2.3
    assert m["mtp_accept_pct"] == 78.0
    assert m["backbone_ms"] == 12.4
    assert m["mtp_head_ms"] == 3.1
    assert m["moe_hit_pct"] == 91.5
    assert m["ssd_fetched_mb"] == 4.2


def test_compute_summary_cold_and_warm() -> None:
    cold = [
        {"name": "warmup", "measured": False, "server_tok_s": 1.0, "non_empty": True, "char_len": 2},
        {"name": "coding_warm", "measured": True, "server_tok_s": 20.0, "moe_hit_pct": 80.0, "ssd_fetched_mb": 12.0, "mtp_tok_per_cycle": 2.0, "non_empty": True, "char_len": 50},
        {"name": "code_edit_burst", "measured": True, "server_tok_s": 30.0, "moe_hit_pct": 90.0, "ssd_fetched_mb": 8.0, "mtp_tok_per_cycle": 2.4, "non_empty": True, "char_len": 60},
    ]
    warm = [
        {"name": "coding_warm", "measured": True, "server_tok_s": 40.0, "non_empty": True, "char_len": 50},
        {"name": "code_edit_burst", "measured": True, "server_tok_s": 50.0, "non_empty": True, "char_len": 60},
    ]
    summary = bench.compute_summary(cold, warm_rows=warm, swap_start_mb=10.0, swap_end_mb=12.5)
    assert summary["cold_measured_mean_tok_s"] == 25.0
    assert summary["warm_measured_mean_tok_s"] == 45.0
    assert summary["mean_hit_pct"] == 85.0
    assert summary["total_ssd_mb"] == 20.0
    assert summary["mean_mtp_tpc"] == 2.2
    assert summary["swap_delta_mb"] == 2.5
    assert summary["all_sane"] is True


def test_dry_run_cli(capsys) -> None:
    rc = bench.main([
        "--runtime", "omlx0810_accel",
        "--model", "glm53_r48",
        "--profile", "zero_shot_online",
        "--extra-env", "OMLX_HOTROUTE_ONLINE_TARGET_MISS=0.2",
        "--dry-run",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model_id"] == "Jundot-GLM-5.3-Flash-oQ4e-mtp"
    assert out["resident_fraction"] == 0.48
    assert out["omlx_steer_profiles_stripped"] is True
    assert len(out["prompts"]) == 6


def test_dry_run_cli_resident_fraction_override(capsys) -> None:
    rc = bench.main([
        "--runtime", "omlx0810_accel",
        "--model", "glm53_r48",
        "--resident-fraction", "0.45",
        "--dry-run",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["resident_fraction"] == 0.45

