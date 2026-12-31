"""CPU unit tests for scripts.replay_staging_cross.verify_frozen."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from scripts.replay_staging_cross import verify_frozen

BENEFITS = (25, 50)
COSTS = (0, 1, 2, 5, 10, 20)

CHOICES = [0, 1, 2] * 13
THRESHOLDS = [None, 0.5, 0.51] * 13


def _make_record(benefit: int, cost: int) -> dict[str, Any]:
    return {
        "benefit": benefit,
        "cost": cost,
        "choices": list(CHOICES),
        "thresholds": list(THRESHOLDS),
        "train_bound": 80,
        "train_actual": 90,
        "test_actual": 85,
    }


def _make_payload(*, fit_sha256: str = "sha256-base", cutoff: float = 0.5) -> dict[str, Any]:
    records = [_make_record(b, c) for b in BENEFITS for c in COSTS]
    return {
        "fit_sha256": fit_sha256,
        "cutoff": cutoff,
        "records": records,
        "globals": {
            "a_audit": {"cutoff": 0.5},
            "c_max_net_f050": {"cutoff": 0.67},
            "d_max_net_f025": {"cutoff": 0.8},
        },
    }


def test_accepts_different_test_actual_with_same_fitting_info() -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    for idx, rec in enumerate(fresh["records"]):
        rec["test_actual"] = 10 + idx
    verify_frozen(fresh, ref)


@pytest.mark.parametrize("field", ["fit_sha256", "cutoff"])
@pytest.mark.parametrize("mutate", ["modify", "missing"])
def test_rejects_modified_or_missing_fit_header(field: str, mutate: str) -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    if mutate == "modify":
        fresh[field] = "changed" if field == "fit_sha256" else 0.99
    else:
        fresh.pop(field)
    with pytest.raises(ValueError, match="mismatch"):
        verify_frozen(fresh, ref)


@pytest.mark.parametrize("field", ["choices", "thresholds", "train_bound", "train_actual"])
def test_rejects_changed_record_fitting_fields(field: str) -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    target = fresh["records"][0]
    if field == "choices":
        target["choices"] = [0] * 39
    elif field == "thresholds":
        target["thresholds"] = [None, 0.5] * 19 + [None]
    else:
        target[field] = 70
    with pytest.raises(ValueError, match="Frozen mismatch"):
        verify_frozen(fresh, ref)


@pytest.mark.parametrize("rule", ["a_audit", "c_max_net_f050", "d_max_net_f025"])
def test_rejects_changed_global_cutoff(rule: str) -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    fresh["globals"][rule]["cutoff"] = 0.555
    with pytest.raises(ValueError, match="Global cutoff mismatch"):
        verify_frozen(fresh, ref)


def test_rejects_missing_price_pair() -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    fresh["records"].pop()
    with pytest.raises(ValueError, match="12-pair sequence"):
        verify_frozen(fresh, ref)


def test_rejects_reordered_price_pairs() -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    fresh["records"][0], fresh["records"][1] = fresh["records"][1], fresh["records"][0]
    with pytest.raises(ValueError, match="12-pair sequence"):
        verify_frozen(fresh, ref)


def test_rejects_duplicate_price_pair() -> None:
    ref = _make_payload()
    fresh = copy.deepcopy(ref)
    fresh["records"][-1] = copy.deepcopy(fresh["records"][0])
    with pytest.raises(ValueError, match="12-pair sequence"):
        verify_frozen(fresh, ref)
