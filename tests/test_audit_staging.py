from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_staging as aud
from scripts import replay_lookahead as replay
from scripts import replay_staging as rs


def test_align_events_blocks_layers_cutoff_and_trailing_neginf() -> None:
    base_span = np.array([[2, 2, 1], [0, 3, 2]], dtype=np.int64)  # 2 blocks, 3 layers (including layer 0)
    vals_span = np.array(
        [
            [
                [0.1, 0.1, -np.inf],
                [0.5, 0.5, -np.inf],
                [0.8, 0.2, -np.inf],
            ],
            [
                [0.1, -np.inf, -np.inf],
                [0.6, -np.inf, -np.inf],
                [0.9, 0.5, -np.inf],
            ],
        ],
        dtype=np.float64,
    )  # 2 blocks, 3 layers, 3 slots
    succ_span = np.array(
        [
            [
                [False, False, False],
                [True, True, False],
                [True, False, False],
            ],
            [
                [False, False, False],
                [False, False, False],
                [True, True, False],
            ],
        ],
        dtype=bool,
    )

    vals_span = vals_span[:, 1:, :]
    succ_span = succ_span[:, 1:, :]
    base_flat, sizes_flat, succ_flat = aud._align_events(base_span, vals_span, succ_span, cutoff=0.5)

    assert base_flat.tolist() == [2, 2, 1, 0, 3, 2]
    assert sizes_flat.tolist() == [0, 0, 1, 0, 1, 1]
    assert succ_flat.shape == (6, 3)
    assert succ_flat.tolist() == [
        [False, False, False],
        [False, False, False],
        [True, False, False],
        [False, False, False],
        [False, False, False],
        [True, False, False],
    ]


def test_skip_dispatch_oracle_uses_prior_demand_only() -> None:
    base_flat = np.array([100, 3, 100], dtype=np.int64)
    succ_flat = np.array(
        [
            [True, True, True],
            [True, True, True],
            [True, True, True],
        ],
        dtype=bool,
    )
    # Rate 5%: step 0 has prior=0 -> 0; step 1 has prior=100 -> 5 (capped to 3); step 2 has prior cumulative misses=103 -> 3+3=6
    assert aud._skip_dispatch_oracle(base_flat, succ_flat, rate_pct=5) == 6


def test_select_additive_target_multiples_and_tie_breaking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aud, "TARGET_CANDIDATES", (0, 1, 2, 4, 8, 16))
    slots = 3  # multiples: 0, 3, 6, 12, 24, 48

    def fake_replay(base_i: Any, v_i: Any, h_i: Any, audit_cut: float, target: int) -> Dict[str, int]:
        if target in (6, 12):
            return {"demand": 4, "covered": 3, "wasted": 1, "withheld": 1}
        if target == 24:
            return {"demand": 4, "covered": 3, "wasted": 2, "withheld": 1}
        return {"demand": 4, "covered": 1, "wasted": 0, "withheld": 3}

    monkeypatch.setattr(aud.pace, "replay", fake_replay)

    base_fit = np.ones((2, 2), dtype=np.int64)
    v_fit = np.zeros((2, 2, slots), dtype=np.float64)
    h_fit = np.zeros((2, 2, slots), dtype=bool)

    chosen, cal = aud._select_additive_target(base_fit, v_fit, h_fit, audit_cut=0.5, slots=slots)
    assert chosen == 6
    assert cal == {"demand": 8, "covered": 6, "wasted": 2, "withheld": 2}


def _make_dev_entries(router: str, cutoff: float, digest: str, cal: Dict[str, int], eval_row: Dict[str, int]) -> List[Dict[str, Any]]:
    rankers = ("selective", "additive", "context")
    cutoffs = ("a_audit", "c1", "c2", "c3", "c4", "c5")
    entries: List[Dict[str, Any]] = []
    for ranker in rankers:
        for slots in (1, 3):
            for rule in cutoffs:
                entries.append(
                    {
                        "router": router,
                        "slots": slots,
                        "ranker": ranker,
                        "cutoff_rule": rule,
                        "rate_pct": 5,
                        "cutoff": cutoff,
                        "fit_sha256": digest,
                        "calibration": dict(cal),
                        "totals": dict(eval_row),
                        "per_span": [dict(eval_row)],
                    }
                )
    return entries


def _setup_audit_env(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    monkeypatch.setattr(replay.pf, "lfu_residents", lambda x, initial: np.zeros_like(x, dtype=bool))
    monkeypatch.setattr(replay.pf, "history_scores", lambda span: (np.zeros((1, 1, 3), dtype=np.float32),))
    monkeypatch.setattr(replay, "threshold", lambda v, h, base_sum, rate_pct: 0.7)

    scores = np.broadcast_to(np.array([0.9, 0.6, -np.inf], dtype=np.float64), (5, 1, 1, 3)).copy()
    hits = np.broadcast_to(np.array([True, False, False], dtype=bool), (5, 1, 1, 3)).copy()
    digest = "ab" * 32

    def fake_fit_rankers(d_mode, initial, v_mode, g_mode, before, recent, previous, fit_spans):
        out = {
            "selective": (scores, hits, None),
            "additive": (scores, hits, None),
            "context": (scores, hits, None),
        }
        digests = {"selective": digest, "additive": digest, "context": digest}
        return out, None, None, digests

    monkeypatch.setattr(rs, "_fit_rankers", fake_fit_rankers)

    initial = np.zeros((2, 3), dtype=bool)
    vec = np.array([True, False, False], dtype=bool)
    d_mode = np.broadcast_to(vec, (5, 1, 2, 3)).copy()
    v_mode = np.zeros((5, 1, 1, 3), dtype=np.float64)
    g_mode = np.zeros((5, 1, 1, 3), dtype=np.float64)

    cal = {"demand": 8, "covered": 0, "wasted": 0, "withheld": 4}
    eval_row = {"demand": 2, "covered": 0, "wasted": 0, "withheld": 1}
    entries = _make_dev_entries("mode_a", 0.7, digest, cal, eval_row)
    assert len(entries) == 36
    return {
        "initial": initial,
        "d_mode": d_mode,
        "v_mode": v_mode,
        "g_mode": g_mode,
        "entries": entries,
        "digest": digest,
        "cal": cal,
        "eval_row": eval_row,
    }


def test_audit_mode_valid_and_feedback_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _setup_audit_env(monkeypatch)

    res = aud.audit_mode(
        env["initial"],
        env["d_mode"],
        env["v_mode"],
        env["g_mode"],
        "mode_a",
        env["entries"],
    )
    assert len(res) == 4
    additive_entries = [r for r in res if r["ranker"] == "additive"]
    assert additive_entries
    for item in additive_entries:
        assert item["feedback"]["selected_target"] == 0


def test_audit_mode_rejects_mismatches_duplicates_and_wrong_router(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _setup_audit_env(monkeypatch)

    # Mismatched calibration
    bad_cal = [dict(e, calibration=dict(e["calibration"], withheld=99)) for e in env["entries"]]
    with pytest.raises(ValueError):
        aud.audit_mode(env["initial"], env["d_mode"], env["v_mode"], env["g_mode"], "mode_a", bad_cal)

    # Mismatched per_span withheld
    bad_span = []
    for e in env["entries"]:
        row = dict(e["per_span"][0], withheld=99)
        bad_span.append(dict(e, per_span=[row]))
    with pytest.raises(ValueError):
        aud.audit_mode(env["initial"], env["d_mode"], env["v_mode"], env["g_mode"], "mode_a", bad_span)

    # Changed digest
    bad_digest = [dict(e, fit_sha256="0" * 64) for e in env["entries"]]
    with pytest.raises(ValueError):
        aud.audit_mode(env["initial"], env["d_mode"], env["v_mode"], env["g_mode"], "mode_a", bad_digest)

    # Duplicate keys
    dup = list(env["entries"])
    dup[-1] = dict(dup[0])
    with pytest.raises(ValueError):
        aud.audit_mode(env["initial"], env["d_mode"], env["v_mode"], env["g_mode"], "mode_a", dup)

    # Wrong router
    wrong_router = [dict(e, router="other_mode") for e in env["entries"]]
    with pytest.raises(ValueError):
        aud.audit_mode(env["initial"], env["d_mode"], env["v_mode"], env["g_mode"], "mode_a", wrong_router)
