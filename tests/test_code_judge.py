from __future__ import annotations

import sys

import pytest

from benchmarks import code_judge


_ROW = {
    "entry_point": "add",
    "prompt": "def add(a: int, b: int) -> int:\n    \"\"\"Return sum.\"\"\"\n",
    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
}


def test_package_extracts_first_python_fence_and_preserves_prefix():
    text = "noise\n```python\ndef add(a, b):\n    return a + b\n```\n```python\ndef add(a, b):\n    return 0\n```"
    packaged = code_judge.package(_ROW, text)
    assert packaged["entry"] == "add"
    assert packaged["tests"] == _ROW["test"]
    assert packaged["header"] == ""
    assert "return a + b" in packaged["code"]
    assert "return 0" not in packaged["code"]


@pytest.mark.parametrize(
    "entry_point,prompt",
    [
        ("123bad", "def foo():\n    pass\n"),
        ("add", "def sub(a, b):\n    pass\n"),
    ],
)
def test_package_rejects_invalid_entry_or_missing_def(entry_point, prompt):
    row = {"entry_point": entry_point, "prompt": prompt, "test": "def check(c):\n    pass\n"}
    with pytest.raises(ValueError):
        code_judge.package(row, "def add(a, b):\n    return a + b\n")


def test_execute_non_darwin_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(code_judge.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="macOS"):
        code_judge.execute({"probe": True})


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS isolated code grader")
def test_execute_rejects_oversized_payload():
    payload = {"code": "x" * (code_judge.LIMIT + 10), "entry": "add", "tests": ""}
    with pytest.raises(ValueError, match="size"):
        code_judge.execute(payload)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS isolated code grader")
def test_macos_probe_isolated():
    assert code_judge.execute({"probe": True}) == "isolated"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS isolated code grader")
def test_macos_pass_and_wrong_answer_assertion():
    good = code_judge.package(_ROW, "def add(a, b):\n    return a + b\n")
    assert code_judge.execute(good) == "pass"

    wrong = code_judge.package(_ROW, "def add(a, b):\n    return a - b\n")
    assert code_judge.execute(wrong) == "assertion"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS isolated code grader")
@pytest.mark.parametrize(
    "answer,expected",
    [
        ("def add(a, b):\n    return (\n", "syntax"),
        ("def add(a, b):\n    import os\n    return a + b\n", "unsupported"),
        ("add = 1\n", "entry"),
    ],
)
def test_macos_packaging_and_ast_rejections(answer, expected):
    packaged = code_judge.package(_ROW, answer)
    assert code_judge.execute(packaged) == expected


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS isolated code grader")
def test_macos_runtime_exception_status():
    row = {
        "entry_point": "inv",
        "prompt": "def inv(x: float) -> float:\n    pass\n",
        "test": "def check(candidate):\n    candidate(0)\n",
    }
    packaged = code_judge.package(row, "def inv(x):\n    return 1 / x\n")
    assert code_judge.execute(packaged) == "exception"
