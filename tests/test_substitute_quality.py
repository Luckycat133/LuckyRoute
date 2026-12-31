"""Two-corpus protocol, diagnostics and pairing without loading a checkpoint."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import numpy as np
import pytest

from benchmarks import substitute_quality as experiment
from scripts import summarize_substitutes as audit


def test_group_boundaries_deduplicate_before_shuffling(monkeypatch):
    monkeypatch.setitem(experiment.DATA, "small", ("Example", "x", "y", 49, 48, 19))
    rows = [dict(x=f"question {i}", y=str(i)) for i in range(48)]+[dict(x="question 3", y="alt")]
    desc, pieces = experiment.groups(rows, "small", lambda text: list(range(520)))
    assert all(len(x) == 513 and x.dtype == np.dtype("<i8") for x in pieces)
    assert sorted(i for g in desc["groups"] for i in g["indices"]) == list(range(48))
    with pytest.raises(ValueError, match="undersized"):
        experiment.groups(rows, "small", lambda text: list(range(512)))
    with pytest.raises(ValueError, match="size"):
        experiment.groups(rows[1:], "small", lambda text: [])


def test_freeze_and_separation(tmp_path):
    plan = experiment.read_plan()
    for kind, (_, _, _, size, unique, _) in experiment.DATA.items():
        records = plan["corpora"][kind]["groups"]
        assert len(records) == experiment.GROUPS
        assert min(g["token_count"] for g in records) > experiment.LENGTH
        indices = [i for g in records for i in g["indices"]]
        assert len(indices) == len(set(indices)) == unique and max(indices) < size
        assert len({g["span_sha256"] for g in records}) == len(records)
    changed = tmp_path/"changed.json"
    changed.write_bytes(experiment.PLAN.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="changed"):
        experiment.read_plan(changed)


def _checks():
    rng = np.random.default_rng(213)
    z = rng.uniform(-1., 1., (64, 16)).astype("f")
    g = rng.uniform(.1, 2., (64, 16)).astype("f")
    hot = np.arange(16) % 2 == 0
    select = experiment.Selector()
    for _ in range(40):
        ids = select(np, "restricted", z, g, hot, None, None, None)
        assert ids.shape == (64, 6)
    return select.collect(np)


def test_reject_infeasible_diagnostics():
    checks = _checks()
    audit.audit(checks)
    for patch in (dict(union_errors=1), dict(overlap_errors=1), dict(full_changes=1.5),
                  dict(exchange_tv_increases=17), dict(full_tv_delta=math.nan),
                  dict(full_changes=0, exchange_changes=1, exchange_vs_full=9)):
        with pytest.raises(ValueError):
            audit.audit(dict(checks, **patch))


def test_paired_groups_and_input_fingerprints():
    desc = experiment.read_plan()["corpora"]["math"]
    row = dict(nll=2., kl=0., top1=512, vocab=129280, cold_union=4000, cold_assignments=5600,
               gate_tv=0., max_gate_tv=0.)
    scores = {mode: dict(row) for mode in experiment.MODES}
    scores["proposal"].update(nll=2.01, kl=.01)
    entry = dict(scores=scores, check=_checks(), native_checks=40)
    entries = [dict(deepcopy(entry), span_sha256=x["span_sha256"]) for x in desc["groups"]]
    result = audit.corpus(entries, desc)
    assert result["native_checks"] == 960 and result["positions"] == 12288
    pair = result["contrasts"]["restricted_vs_proposal"]
    assert pair["rel_ppl_pct_ci95"] == pytest.approx([100*math.expm1(-.01)]*2)
    entries[0]["span_sha256"] = entries[1]["span_sha256"]
    with pytest.raises(ValueError, match="input"):
        audit.corpus(entries, desc)


def _valid_payload(monkeypatch, versions):
    plan = experiment.read_plan()
    base = json.loads(audit.BASE.read_bytes())
    checks = _checks()
    row = dict(nll=2., kl=0., top1=512, vocab=129280, cold_union=4000, cold_assignments=5600,
               gate_tv=0., max_gate_tv=0.)
    scores = {mode: dict(row) for mode in experiment.MODES}
    corpora = {}
    for kind in experiment.DATA:
        desc = plan["corpora"][kind]
        corpora[kind] = [
            dict(scores=deepcopy(scores), check=deepcopy(checks), native_checks=experiment.LAYERS,
                 span_sha256=g["span_sha256"])
            for g in desc["groups"]
        ]
    monkeypatch.setattr(experiment, "sources", lambda: {"stub": "ok"})
    return {
        "complete": True,
        "plan_sha256": experiment.FROZEN,
        "sources": {"stub": "ok"},
        "corpora": corpora,
        "hot_start_sha256": experiment.q.digest(experiment.hot_start_payload()),
        "physical_fraction": experiment.q.RESIDENT_FRACTION,
        "model": base["model"],
        "hardware": base["hardware"],
        "versions": dict(versions),
        "model_files": {
            "config.json": base["files"]["config.json"],
            "tokenizer.json": plan["tokenizer_sha256"],
            "model.safetensors.index.json": base["files"]["model.safetensors.index.json"],
        },
    }


def test_recorded_runtime_pinning_and_rejections(monkeypatch):
    newer_versions = dict(audit.RECORDED_RUNTIME_VERSIONS)
    payload = _valid_payload(monkeypatch, newer_versions)
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()

    # Strict default rejects newer runtime.
    with pytest.raises(ValueError, match="runtime"):
        audit.summarize(payload)

    # Archive succeeds when digest and exact versions match.
    monkeypatch.setattr(audit, "RECORDED_RUNTIME_SHA256", digest)
    summary = audit.summarize_recorded(raw)
    assert summary["runtime_mode"] == "recorded_runtime"
    assert summary["recorded_runtime_sha256"] == digest
    assert summary["recorded_runtime_versions"] == newer_versions
    assert summary["scope"] == experiment.read_plan()["scope"]
    assert summary["comparison_scope"] == "within-run-only"
    assert "historical_comparison" not in summary

    # Tampering is rejected.
    tampered = bytearray(raw)
    tampered[-2] = ord("1") if tampered[-2] != ord("1") else ord("0")
    with pytest.raises(ValueError, match="digest"):
        audit.summarize_recorded(bytes(tampered))

    # Inconsistent versions are rejected even if mock digest matches.
    bad_payload = deepcopy(payload)
    bad_payload["versions"]["mlx"] = "0.32.4"
    bad_raw = json.dumps(bad_payload, sort_keys=True).encode("utf-8")
    monkeypatch.setattr(audit, "RECORDED_RUNTIME_SHA256", hashlib.sha256(bad_raw).hexdigest())
    with pytest.raises(ValueError, match="version"):
        audit.summarize_recorded(bad_raw)
