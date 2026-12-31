"""Exact GSM8K scoring. No fallback to a number in an unfinished response."""
from __future__ import annotations

from decimal import Decimal
import re

_ANSWER = re.compile(
    r"####[ \t]*\$?([+-]?(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\.?"
)


def extract_answer(text: str) -> str | None:
    """Read a complete numeric marker on the last non-empty answer line."""
    if not isinstance(text, str):
        return None
    visible = text.rsplit("</think>", 1)[-1].strip()
    if not visible or "<think>" in visible:
        return None
    match = _ANSWER.fullmatch(visible.splitlines()[-1].strip())
    if match is None:
        return None
    value = Decimal(match[1].replace(",", ""))
    if not value:
        return "0"
    digits = format(value, "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def parse_gold(solution: str) -> str:
    value = extract_answer(solution)
    if value is None:
        raise ValueError("expected a marked numeric reference")
    return value


def grade(text: str, gold: str, finish: str) -> dict:
    if finish not in ("stop", "length"):
        raise ValueError("unexpected finish reason")
    expected, prediction = parse_gold(gold), extract_answer(text)
    return {"prediction": prediction, "truncated": finish == "length",
            "correct": finish == "stop" and prediction == expected}
