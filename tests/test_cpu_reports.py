"""Tests for CPU report replay and strict JSON comparison."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import cpu_reports as mod


def test_reports_unique_and_scripts_present():
    specs = mod.reports(mod.ROOT)
    names = [s[0] for s in specs]
    assert len(names) >= 60
    assert len(names) == len(set(names))
    for _, producer, *_ in specs:
        assert (mod.ROOT / "scripts" / f"{producer}.py").is_file()


def test_compare_checks(tmp_path: Path):
    exp = tmp_path / "exp.json"
    act = tmp_path / "act.json"
    exp.write_text(json.dumps({"flag": 1, "val": 1.0, "ignored": "a", "nested": [{"k": 1}]}))
    act.write_text(json.dumps({"flag": True, "val": 1.0, "ignored": "b", "nested": [{"k": 1}]}))
    with pytest.raises(ValueError, match="type|bool|mismatch"):
        mod.compare(act, exp, ignore=("ignored",))
    act.write_text(json.dumps({"flag": 1, "val": 1.0 + 5e-9, "ignored": "b", "nested": [{"k": 1}]}))
    mod.compare(act, exp, ignore=("ignored",), tolerance=1e-8)
    with pytest.raises(ValueError, match="numeric|tolerance"):
        mod.compare(act, exp, ignore=("ignored",), tolerance=1e-12)
    act.write_text('{"flag": 1, "val": NaN, "ignored": "a", "nested": [{"k": 1}]}')
    with pytest.raises(ValueError, match="numeric"):
        mod.compare(act, exp)
    dup = tmp_path / "dup.json"
    dup.write_text('{"k": 1, "k": 2}')
    with pytest.raises(ValueError, match="duplicate"):
        mod.compare(dup, exp)


def test_run_jobs_and_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    scripts_dir = tmp_path / "scripts"
    results_dir = tmp_path / "benchmarks" / "results"
    scripts_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    ok_script = scripts_dir / "ok_prod.py"
    ok_script.write_text("""import json, pathlib, sys
pathlib.Path(sys.argv[-1]).write_text(json.dumps({"ok": 1}))
""")
    bad_script = scripts_dir / "bad_prod.py"
    bad_script.write_text("import sys; sys.exit(2)\n")
    (results_dir / "r1.json").write_text('{"ok": 1}')
    (results_dir / "r2.json").write_text('{"ok": 1}')
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "reports", lambda d: (("r1", "ok_prod"), ("r2", "ok_prod")))
    for jobs in (1, 2):
        out = tmp_path / f"out_{jobs}"
        out.mkdir()
        mod.run(out, jobs)
    monkeypatch.setattr(mod, "reports", lambda d: (("r1", "bad_prod"),))
    (tmp_path/"out_bad").mkdir()
    with pytest.raises(RuntimeError, match="exited 2"):
        mod.run(tmp_path / "out_bad", 1)
    (results_dir / "r1.json").write_text('{"ok": 2}')
    monkeypatch.setattr(mod, "reports", lambda d: (("r1", "ok_prod"),))
    (tmp_path/"out_schema").mkdir()
    with pytest.raises(ValueError, match="numeric"):
        mod.run(tmp_path / "out_schema", 1)


def test_guard_report_paths_and_worker_bound(tmp_path, monkeypatch):
    for jobs in (0, -1, True):
        with pytest.raises(ValueError, match="positive"):
            mod.run(tmp_path, jobs)
    monkeypatch.setattr(mod, "reports", lambda path: (("a", "one"), ("a", "two")))
    with pytest.raises(ValueError, match="fresh"):
        mod.run(tmp_path, 2)
    monkeypatch.setattr(mod, "reports", lambda path: (("a", "one"),))
    (tmp_path/"a.json").write_text("{}")
    with pytest.raises(ValueError, match="fresh"):
        mod.run(tmp_path, 2)
