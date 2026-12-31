"""CPU-only tests for frozen benchmarks.staging_quality."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest

from benchmarks import staging_quality as sq


def _records(scale: int = 1):
    out = {}
    for c_idx, corpus in enumerate(sq.CORPORA):
        by_mode = {}
        for m_idx, mode in enumerate(sq.la.MODES):
            rows = []
            for w in range(sq.WINDOWS):
                base = (c_idx + 1) * 100 + (m_idx + 1) * 10 + w + scale
                rows.append((
                    np.full((4, 2), base % 250, dtype=np.float32),
                    np.full((4, 2), (base + 1) % 250, dtype=np.float32),
                    np.full((4,), (base * scale) % 255, dtype=np.int64),
                    np.full((4,), ((w % 2 * 2 - 1) * ((base % 60) + 1)), dtype=np.int64),
                ))
            by_mode[mode] = rows
        out[corpus] = by_mode
    return out


def _spans():
    return [[hashlib.sha256(f"{c}-{w}".encode()).hexdigest() for w in range(sq.WINDOWS)] for c in sq.CORPORA]


def test_frozen_plan_and_substitute_disjointness(tmp_path):
    plan = sq.read_plan()
    sub_plan = sq.sub.read_plan()
    assert sq.q.digest(sq.PLAN.read_bytes()) == sq.FROZEN
    assert plan["layout"]["threshold"] == sq.q.mass_threshold()
    pairs, win_shas = set(), set()
    for corpus in sq.CORPORA:
        sg = sub_plan["corpora"][corpus]["groups"]
        for idx, g in enumerate(plan["corpora"][corpus]["groups"]):
            assert g["indices"] == sg[idx]["indices"]
            assert g["tail_tokens"] == sg[idx]["token_count"] - sq.TAIL_OFFSET
        wins = plan["corpora"][corpus]["windows"]
        assert len(wins) == 12
        for w in wins:
            pair = tuple(w["pair"])
            assert len(pair) == 2 and pair[0] != pair[1]
            pairs.add((corpus, pair))
            assert sum(w["tail_tokens"]) == sq.WINDOW_TOKENS
            win_shas.add(w["span_sha256"])
    assert len(pairs) == 24
    sub_shas = {g["span_sha256"] for spec in sub_plan["corpora"].values() for g in spec["groups"]}
    assert win_shas.isdisjoint(sub_shas)
    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(sq.PLAN.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed staging plan"):
        sq.read_plan(tampered)


def test_pack_archive_ordering_and_validation():
    spans = _spans()
    rec2 = _records(2)
    packed = sq._pack_archive(rec2, spans)
    n_modes, n_win = len(sq.la.MODES), sq.WINDOWS
    assert packed["spans"].shape == (len(sq.CORPORA), n_win)
    assert packed["count"].dtype == np.uint8 and packed["margin"].dtype == np.int8
    assert packed["count"].size == len(sq.CORPORA) * n_modes * n_win * 4
    assert int(packed["margin"].min()) < 0 and int(packed["margin"].max()) > 0
    np.testing.assert_allclose(packed["demand"][1, 0, 0, 0], rec2["code"][sq.la.MODES[0]][0][0][0])
    bad_spans = [list(r) for r in spans]
    bad_spans[0][0] = "a" * 65
    with pytest.raises(ValueError, match="64-character lowercase hex digests"):
        sq._pack_archive(_records(1), bad_spans)
    short = _records(1)
    short[sq.CORPORA[0]][sq.la.MODES[0]] = short[sq.CORPORA[0]][sq.la.MODES[0]][:-1]
    with pytest.raises(ValueError, match="invalid rows_by_mode"):
        sq._pack_archive(short, spans)


def test_quiet_gpu_guard_and_offline_env(monkeypatch, tmp_path):
    actual_plan = json.loads(sq.PLAN.read_bytes())
    monkeypatch.setattr(sq, "make_plan", lambda paths, model: (actual_plan, {c: [] for c in sq.CORPORA}))
    monkeypatch.delenv("LUCKYROUTE_QUIET_GPU", raising=False)
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    args = type("Args", (), {
        "math": tmp_path / "m.arrow", "code": tmp_path / "c.arrow", "model": tmp_path / "model",
        "out": tmp_path / "out.json", "plan": sq.PLAN, "archive": tmp_path / "a.npz",
        "live": True, "freeze": False,
    })()
    with pytest.raises(SystemExit, match="quiet_gpu_runner"):
        sq.run(args)
    assert os.environ["HF_DATASETS_OFFLINE"] == "1" and os.environ["HF_HUB_OFFLINE"] == "1"
