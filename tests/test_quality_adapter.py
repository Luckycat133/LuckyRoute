"""Isolated unit and macOS smoke tests for benchmarks.quality_adapter."""

from __future__ import annotations

import sys
import types
from typing import Any, Dict

import pytest

from benchmarks import code_judge, extended_judge
from benchmarks import quality_adapter as qa


def _make_shim_factory(calls: list[Dict[str, Any]], *, limit: int = 160_000, wall: float = 30.0, verdict: Any = "pass", exc: BaseException | None = None):
    def _loader(base_module: Any) -> Any:
        shim = types.SimpleNamespace(LIMIT=limit, WALL=wall)

        def _execute(payload: Dict[str, Any]) -> Any:
            calls.append({
                "module": getattr(base_module, "__name__", str(base_module)),
                "wall": shim.WALL,
                "limit": shim.LIMIT,
                "payload": payload,
            })
            if exc is not None:
                raise exc
            return verdict

        shim.execute = _execute
        return shim

    return _loader


def test_grade_pass_and_deadline_does_not_mutate_module_global(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    original_wall = getattr(code_judge, "WALL", None)
    monkeypatch.setattr(qa, "_load_module_copy", _make_shim_factory(calls, wall=20.0, verdict="pass"))

    ok, reason = qa._grade({"entry": "f", "code": "def f(): return 1"}, timeout_s=2.5, expanded=False)

    assert (ok, reason) == (True, "ok")
    assert len(calls) == 1
    assert calls[0]["module"] == code_judge.__name__
    assert calls[0]["wall"] == 2.5
    assert getattr(code_judge, "WALL", None) == original_wall


def test_grade_unknown_verdict_is_not_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    monkeypatch.setattr(qa, "_load_module_copy", _make_shim_factory(calls, verdict="maybe_ok"))

    ok, reason = qa._grade({"entry": "f"}, timeout_s=1.0, expanded=False)

    assert ok is False
    assert reason == "maybe_ok"


def test_grade_oversize_rejected_before_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    monkeypatch.setattr(qa, "_load_module_copy", _make_shim_factory(calls, limit=32, verdict="pass"))

    ok, reason = qa._grade({"entry": "f", "code": "x" * 200}, timeout_s=1.0, expanded=False)

    assert (ok, reason) == (False, "oversize")
    assert calls == []


def test_grade_propagates_runtime_error_without_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    monkeypatch.setattr(
        qa,
        "_load_module_copy",
        _make_shim_factory(calls, exc=RuntimeError("sandbox boom")),
    )

    with pytest.raises(RuntimeError, match="sandbox boom"):
        qa._grade({"entry": "f"}, timeout_s=1.0, expanded=False)
    assert len(calls) == 1


def test_humaneval_expanded_worker_choice_and_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    monkeypatch.setattr(qa, "_load_module_copy", _make_shim_factory(calls, verdict="pass"))
    monkeypatch.setattr(code_judge, "package", lambda problem, completion: {"problem": problem, "completion": completion})

    ok, reason = qa.exec_humaneval_sandbox(
        "def add(a, b):\n",
        "    return a + b\n",
        "assert candidate(1, 2) == 3\n",
        "add",
        timeout_s=1.5,
        expanded=True,
    )

    assert (ok, reason) == (True, "ok")
    assert calls[0]["module"] == extended_judge.__name__


def test_mbpp_fences_separate_raw_tests_and_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Dict[str, Any]] = []
    monkeypatch.setattr(qa, "_load_module_copy", _make_shim_factory(calls, verdict="pass"))

    completion = "```python\ndef double(x):\n    return x * 2\n```"
    tests = ["assert double(3) == 6", "# note: assert is checked"]
    ok, reason = qa.exec_mbpp_sandbox(completion, ["import math"], tests, timeout_s=2.0)

    assert (ok, reason) == (True, "ok")
    payload = calls[0]["payload"]
    assert payload["entry"] == "double"
    assert "def double(x):" in payload["code"]
    assert "```" not in payload["code"]
    assert "def check(candidate):" in payload["tests"]
    assert "assert double(3) == 6" in payload["tests"]


def test_infer_mbpp_entry_builtin_sum_and_multiple_names() -> None:
    assert qa._infer_mbpp_entry(["assert sum([1, 2, 3]) == 6"]) == "sum"
    assert qa._infer_mbpp_entry(["assert len(foo()) == 3"]) == "foo"


def test_mbpp_rejects_empty_no_assert_and_ambiguous_names() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        qa.exec_mbpp_sandbox("def f(): return 1", [], [], timeout_s=1.0)

    # Comment mentions 'assert', but there is no ast.Assert node.
    with pytest.raises(ValueError, match="assert"):
        qa.exec_mbpp_sandbox("def f(): return 1", [], ["# assert comment only"], timeout_s=1.0)

    with pytest.raises(ValueError, match="uniquely determine"):
        qa._infer_mbpp_entry(["assert alpha(1) == beta(1)"])


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only code_judge smoke test")
def test_code_judge_packaged_simple_pass_and_fail() -> None:
    pytest.importorskip("psutil")

    ok_pass, reason_pass = qa.exec_humaneval_sandbox(
        "def add(a, b):\n",
        "    return a + b\n",
        "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "add",
        timeout_s=5.0,
        expanded=False,
    )
    assert ok_pass is True
    assert reason_pass == "ok"

    ok_fail, reason_fail = qa.exec_humaneval_sandbox(
        "def add(a, b):\n",
        "    return a - b\n",
        "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "add",
        timeout_s=5.0,
        expanded=False,
    )
    assert ok_fail is False
    assert reason_fail == "assertion"


def test_load_module_copy_rejects_missing_file() -> None:
    dummy = types.SimpleNamespace(__name__="benchmarks.dummy")
    with pytest.raises(RuntimeError, match="missing __file__"):
        qa._load_module_copy(dummy)
