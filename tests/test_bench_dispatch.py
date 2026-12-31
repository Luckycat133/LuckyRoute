from __future__ import annotations

import hashlib
import pytest

from scripts import bench_dispatch as bench


def _valid_report(monkeypatch) -> dict:
    prov = {src: hashlib.sha256(src.encode()).hexdigest() for src in bench.SOURCES}
    monkeypatch.setattr(bench, "provenance", lambda: prov)
    monkeypatch.setattr(bench.replay, "mass_threshold", lambda: 0.5)
    orders = bench.orders()
    records = []
    for i, (width, sync, row) in enumerate(orders):
        us = {"prefix": (2, 5, 8)[i%3], "layered": (4, 1, 12)[i%3]}
        records.append([width, sync, row, [us.get(m, 1)*1000*bench.LAYERS for m in row]])
    digest_hex = "a" * 64
    return {
        "device": "Apple M2 Ultra",
        "mlx": "0.32.5",
        "metadata": prov,
        "threshold": 0.5,
        "shape": [bench.LAYERS, max(bench.WIDTHS), bench.E],
        "sources": [digest_hex] * 5,
        "signatures": {str(w): {m: digest_hex for m in bench.MODES} for w in bench.WIDTHS},
        "peak_mlx_bytes": 1024,
        "order_seed": bench.SEED,
        "warmups": bench.WARM,
        "records": records,
    }


def test_williams_square_balance_and_cell_counts():
    rows = bench.orders()
    assert len(rows) == bench.REPS * len(bench.WIDTHS) * len(bench.SYNCS) * len(bench.MODES)
    n = len(bench.MODES)
    for cell_idx in range(bench.REPS * len(bench.WIDTHS) * len(bench.SYNCS)):
        square = [r[2] for r in rows[cell_idx * n : (cell_idx + 1) * n]]
        pos_counts = {m: [0] * n for m in bench.MODES}
        adj_counts = {(a, b): 0 for a in bench.MODES for b in bench.MODES if a != b}
        for row in square:
            assert sorted(row) == sorted(bench.MODES)
            for pos, mode in enumerate(row):
                pos_counts[mode][pos] += 1
            for a, b in zip(row, row[1:]):
                adj_counts[(a, b)] += 1
        assert all(c == 1 for counts in pos_counts.values() for c in counts)
        assert all(c == 1 for c in adj_counts.values())


def test_pair_before_summarizing(monkeypatch):
    report = _valid_report(monkeypatch)
    summary = bench.summarize(report)
    assert summary["calls_timed"] == 57_600
    assert len(summary["summary"]) == len(bench.WIDTHS)*len(bench.SYNCS)
    for row in summary["summary"]:
        assert row["blocks"] == 30
        assert row["us_per_call"]["prefix"]["median"] == 5.
        assert row["us_per_call"]["layered"]["median"] == 4.
        assert row["paired_difference_us"]["prefix_vs_layered"]["median"] == -2.


@pytest.mark.parametrize("case", ["hash", "digest", "order", "counts", "duration", "peak"])
def test_changed_measurement(monkeypatch, case):
    report = _valid_report(monkeypatch)
    if case == "hash":
        report["metadata"] = {}
    if case == "digest":
        report["signatures"]["1"]["uniform"] = "bad"
    if case == "order":
        report["records"][0][2].reverse()
    if case == "counts":
        report["records"][1][3].pop()
    if case == "duration":
        report["records"][-1][3][0] = 0
    if case == "peak":
        report["peak_mlx_bytes"] = 50_000_000
    with pytest.raises(ValueError):
        bench.summarize(report)

