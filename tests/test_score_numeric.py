"""Unit tests for scripts/score_numeric.py."""

from __future__ import annotations

import sys
from decimal import localcontext
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.score_numeric import extract_answer, grade, parse_gold  # noqa: E402


class TestParseGold:
    def test_positive_integer_and_decimal(self):
        assert parse_gold("Step 1\n#### 42") == "42"
        assert parse_gold("Calc\n  #### $1,234.50.") == "1234.5"
        assert parse_gold("#### -0.00") == "0"
        assert parse_gold("#### +0") == "0"

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "42",
            "#### ",
            "#### 1/2",
            "#### 1e5",
            "#### NaN",
            "#### 1,23,456",
            "#### 1 + 1",
            "#### 42 42",
            "<think>\n#### 42",
        ],
    )
    def test_rejects_invalid_gold(self, bad: str):
        with pytest.raises(ValueError):
            parse_gold(bad)


class TestExtractAnswer:
    def test_positive_cases(self):
        assert extract_answer("Work\n#### 72") == "72"
        assert extract_answer("Work\n  ####  $12,345.00  ") == "12345"
        assert extract_answer("Work\n#### -3.1400.") == "-3.14"
        assert extract_answer("Work\n#### -0") == "0"
        assert extract_answer("Work\n#### +100") == "100"

    def test_think_tag_handling(self):
        text = "<think>\n#### 999\nDraft 123\n</think>\nFinal calc\n#### 42"
        assert extract_answer(text) == "42"

    def test_rejects_unclosed_think(self):
        assert extract_answer("<think>\n#### 42") is None
        assert extract_answer("prefix <think> #### 42") is None

    def test_stale_markers_and_no_fallback(self):
        # Marker not on final line -> None (no fallback to last number)
        assert extract_answer("#### 42\nDone.") is None
        assert extract_answer("Reasoning 42") is None

    @pytest.mark.parametrize(
        "bad_text",
        [
            "#### 1,23,456",
            "#### 12,34",
            "#### extra text 42",
            "#### 42 extra",
            "#### 2+2",
            "#### 42 42",
            "#### 1/2",
            "#### NaN",
            "#### Infinity",
            "#### 1e5",
            "#### 1E-3",
            "#### ",
            "#### 42...",
        ],
    )
    def test_rejects_invalid_formats(self, bad_text: str):
        assert extract_answer(bad_text) is None

    def test_precision_independence(self):
        text = "#### 1.234567890123456789012345678901234567890"
        with localcontext() as ctx:
            ctx.prec = 5
            assert extract_answer(text) == "1.23456789012345678901234567890123456789"
        with localcontext() as ctx:
            ctx.prec = 100
            assert extract_answer(text) == "1.23456789012345678901234567890123456789"


class TestGrade:
    def test_stop_correct(self):
        res = grade("Reasoning\n#### 1,000.00", "Step\n#### 1000", "stop")
        assert res == {"prediction": "1000", "truncated": False, "correct": True}

    def test_stop_wrong(self):
        res = grade("Reasoning\n#### 999", "Step\n#### 1000", "stop")
        assert res == {"prediction": "999", "truncated": False, "correct": False}

    def test_length_truncated_always_wrong(self):
        res = grade("Reasoning\n#### 1000", "Step\n#### 1000", "length")
        assert res == {"prediction": "1000", "truncated": True, "correct": False}

    def test_unknown_finish_raises(self):
        with pytest.raises(ValueError):
            grade("#### 1000", "#### 1000", "tool_calls")
