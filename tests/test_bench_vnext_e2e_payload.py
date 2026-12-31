from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import bench_vnext_e2e


def test_build_chat_completion_payload_valid():
    payload = bench_vnext_e2e.build_chat_completion_payload(
        model_name="DeepSeek-V4.1-Flash-1214",
        prompt="hello world",
        max_tokens=64,
    )
    assert payload["model"] == "DeepSeek-V4.1-Flash-1214"
    assert payload["messages"] == [{"role": "user", "content": "hello world"}]
    assert payload["max_tokens"] == 64
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("bad_model", ["", "   ", None, 123])
def test_build_chat_completion_payload_invalid_model(bad_model):
    with pytest.raises(ValueError if isinstance(bad_model, str) else TypeError):
        bench_vnext_e2e.build_chat_completion_payload(bad_model, "hi", 16)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_tokens", [0, -5])
def test_build_chat_completion_payload_invalid_max_tokens(bad_tokens):
    with pytest.raises(ValueError):
        bench_vnext_e2e.build_chat_completion_payload("m", "hi", bad_tokens)


def test_stream_chat_completion_http_error_surfaces_body_and_metadata(capsys):
    err_body = b'{"error":{"message":"context length exceeded","type":"invalid_request_error"}}'
    http_err = urllib.error.HTTPError(
        url="http://127.0.0.1:18011/v1/chat/completions",
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=io.BytesIO(err_body),
    )

    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(RuntimeError) as exc_info:
            bench_vnext_e2e.stream_chat_completion(
                port=18011,
                model_name="DeepSeek-V4.1-Flash-1214",
                prompt="x" * 120,
                max_tokens=32,
            )

    msg = str(exc_info.value)
    assert "400" in msg
    assert "context length exceeded" in msg
    assert "model='DeepSeek-V4.1-Flash-1214'" in msg
    assert "prompt_chars=120" in msg
    assert "max_tokens=32" in msg

    captured = capsys.readouterr()
    assert "400" in captured.out
    assert "context length exceeded" in captured.out


def test_build_mode_plan_full_stack_env_values_are_strings():
    spec = bench_vnext_e2e.ModelBenchSpec(
        name="DeepSeek-V4.1-Flash-1214",
        family="deepseek_v41",
        offload_enabled=True,
        resident_fraction=0.5,
        engram_ssd_offload=True,
        calibrated_profile="lucky_pareto_v4",
    )
    plan = bench_vnext_e2e.build_mode_plan(
        mode="lossless_kernels_only",
        model_spec=spec,
        stock_repo=None,
        kernels_repo="/tmp/omlx",
        luckyroute_repo=Path("/Users/Shared/projects/LuckyRoute"),
        full_stack=True,
    )
    assert plan.env_overrides
    for k, v in plan.env_overrides.items():
        assert isinstance(k, str)
        assert isinstance(v, str), f"{k} has non-str value {v!r}"
    for k, expected in bench_vnext_e2e.FULL_STACK_V41_ENV.items():
        if k in {"OMLX_V41_HOT_INIT_K", "OMLX_V41_HOT_INIT_SYNC_K"}:
            continue
        assert plan.env_overrides[k] == expected


def test_safe_hot_init_k_and_build_mode_plan_caps():
    assert bench_vnext_e2e.safe_hot_init_k(0.48) == 176
    assert bench_vnext_e2e.safe_hot_init_k(1.0) == 288
    spec = bench_vnext_e2e.ModelBenchSpec(
        name="DeepSeek-V4.1-Flash-1214",
        family="deepseek_v41",
        offload_enabled=True,
        resident_fraction=0.48,
        engram_ssd_offload=True,
        calibrated_profile="lucky_pareto_v4",
    )
    plan = bench_vnext_e2e.build_mode_plan(
        mode="lossless_kernels_only",
        model_spec=spec,
        stock_repo=None,
        kernels_repo="/tmp/omlx",
        luckyroute_repo=Path("/Users/Shared/projects/LuckyRoute"),
        full_stack=True,
    )
    assert plan.env_overrides["OMLX_V41_HOT_INIT_K"] == "176"
    assert plan.env_overrides["OMLX_V41_HOT_INIT_SYNC_K"] == "160"
    assert plan.env_overrides["OMLX_V41_HOT_INIT_ASYNC"] == "0"


def test_parse_macos_swap_usage():
    raw = "total = 3072.00M  used = 2105.38M  free = 966.62M  (encrypted)"
    parsed = bench_vnext_e2e.parse_macos_swap_usage(raw)
    assert parsed["total_mb"] == 3072.0
    assert parsed["used_mb"] == 2105.38
    assert parsed["free_mb"] == 966.62
    assert parsed["raw"] == raw.strip()



def test_scored_response_uses_visible_content_only():
    stream = io.BytesIO(
        b'data: {"choices":[{"delta":{"reasoning_content":"ignore 10"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"#### 5"},"finish_reason":"stop"}]}\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}\n'
        b'data: [DONE]\n')
    with patch("urllib.request.urlopen", return_value=stream):
        result = bench_vnext_e2e.stream_chat_completion(
            18010, "m", "test", 30, grade_response=lambda s, end: dict(text=s, finish=end))
    assert result["score"] == {"text": "#### 5", "finish": "stop"}
    assert "text_preview" not in result


def test_scored_response_requires_usage():
    stream = io.BytesIO(b'data: {"choices":[{"delta":{"content":"5"},"finish_reason":"stop"}]}\n')
    with patch("urllib.request.urlopen", return_value=stream), pytest.raises(ValueError):
        bench_vnext_e2e.stream_chat_completion(
            18010, "m", "q", 30, grade_response=lambda s, end: {})


def test_temporary_memory_tier_keeps_guard_on(tmp_path):
    import json
    with pytest.raises(ValueError):
        bench_vnext_e2e._configure_isolated_guard(tmp_path, "off")
    bench_vnext_e2e._configure_isolated_guard(tmp_path, "aggressive")
    assert json.loads((tmp_path / "settings.json").read_text()) == {
        "memory": {"prefill_memory_guard": True, "memory_guard_tier": "aggressive"}
    }
    with pytest.raises(FileExistsError):
        bench_vnext_e2e._configure_isolated_guard(tmp_path, "balanced")
