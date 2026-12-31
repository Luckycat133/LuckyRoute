"""Offline tests of the shared benchmark harness and its resume boundary."""
import argparse
import hashlib
import json
from pathlib import Path

import pytest

from scripts import bench_routing_state as mod, bench_numeric as numeric


def test_manifest_and_order():
    plan, prompts, data = mod.build_plan()
    assert plan["rounds"] == 2
    assert plan["order"] == [[1, arm] for arm in mod.MODES] + [[2, arm] for arm in reversed(mod.MODES)]
    assert len(plan["order"]) == 22
    assert plan["profiles_sha256"] == hashlib.sha256(data).hexdigest()
    assert plan["items"][1]["prompt_sha256"] == hashlib.sha256(prompts[1].content.encode()).hexdigest()
    assert plan["guard_tier"] == "aggressive" and plan["hot_init"] == 168
    assert {"bench_routing_state.py", "bench_numeric.py", "mass_metal.py", "verification_thresholds.npz",
            "logical_routing.py"} <= set(plan["sha256"])
    assert all(len(h) == 64 for h in plan["sha256"].values())
    assert all(sum(p["caps_050"]) == 7040 for p in json.loads(data)["profiles"].values())


def test_visible_digest_and_finish():
    assert mod.score_visible_content(None, "hello", "stop") == {
        "content_sha256": hashlib.sha256(b"hello").hexdigest(), "length": 5, "finish": "stop"}
    with pytest.raises(ValueError, match="finish"):
        mod.score_visible_content(None, "short", "error")


def test_guarded_server_and_log_markers(tmp_path, monkeypatch):
    monkeypatch.delenv("LUCKYROUTE_QUIET_GPU", raising=False)
    with pytest.raises(SystemExit, match="quiet_gpu_runner"):
        numeric.serve_arm("mass", "test", tmp_path, [], tmp_path, None)
    assert "[LuckyRoute] frozen logical residents active" in numeric.required_log_markers("fixed_token_mass")
    assert "[LuckyRoute] gate TV ceiling active on Metal" in numeric.required_log_markers("fixed_mass")
    assert "[LuckyRoute] paid-prefix selection active" in numeric.required_log_markers("paid")


def test_mock_server_continuation_and_privacy(tmp_path, monkeypatch):
    plan, prompts, profiles = mod.build_plan()
    args = argparse.Namespace(live=True, resume=False, max_arms=1, out=tmp_path / "study.json",
                              model_dir=tmp_path)
    monkeypatch.setattr(mod, "build_plan", lambda _: (plan, prompts, profiles))
    calls = []

    expected_hot_start_sha256 = numeric.digest(mod.bench.hot_start_payload())

    def fake_server(spec, mode, served_prompts, *args, **kwargs):
        calls.append(mode.mode)
        assert kwargs["guard_tier"] == numeric.GUARD and kwargs["verify_profile"]
        assert Path(mode.env_overrides["OMLX_HOTROUTE_PROFILES_JSON"]).read_bytes() == profiles
        assert kwargs["required_log"] == numeric.required_log_markers(mode.mode)
        rows = {p.name: {"measured": True, "score": kwargs["score"](p, "raw-answer", "stop"),
                         "text_sha16": "c"*16, "completion_tokens": 8}
                for p in served_prompts if p.measured}
        rows["warmup"] = {"text_preview": "private warmup"}
        return {"mode": mode.mode, "guard_tier": numeric.GUARD, "prompts": rows, "profile_verified": True,
                "hot_start_sha256": expected_hot_start_sha256,
                "env_overrides": mode.env_overrides, "omlx_repo": "local-path"}

    monkeypatch.setattr(mod.bench, "run_mode_live", fake_server)
    monkeypatch.setenv("LUCKYROUTE_QUIET_GPU", "1")
    bad_out = tmp_path / "bad_study.json"
    bad_args = argparse.Namespace(live=True, resume=False, max_arms=1, out=bad_out, model_dir=tmp_path)
    monkeypatch.setattr(mod.bench, "run_mode_live",
                        lambda *a, **kw: {**fake_server(*a, **kw), "hot_start_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="different expert initialization"):
        mod.run(bad_args)
    assert not bad_out.exists()
    calls.clear()
    monkeypatch.setattr(mod.bench, "run_mode_live", fake_server)
    mod.run(args)
    assert calls == ["uniform"]
    raw = args.out.read_text()
    assert not any(s in raw for s in ("private warmup", "raw-answer", "local-path", "env_overrides"))
    with pytest.raises(FileExistsError):
        mod.run(args)
    args.resume = True
    modified = json.loads(raw)
    modified["runs"][0]["round"] = 2
    args.out.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="incompatible"):
        mod.run(args)
    args.out.write_text(raw)
    args.max_arms = 22
    mod.run(args)
    assert len(calls) == 22
    assert json.loads(args.out.read_text())["complete"] is True
    with pytest.raises(ValueError, match="completed"):
        mod.run(args)
