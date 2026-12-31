"""Synthetic family reports stay in temporary directories. No model or device required."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import summarize_family_quality as audit
from benchmarks import family_quality as study


@pytest.fixture(params=tuple(study.MODELS))
def bundle(tmp_path, monkeypatch, request):
    key = request.param
    monkeypatch.setattr(study, "RESULTS", tmp_path)
    spec = study.MODELS[key]
    host = dict(hardware="fixture", text_sha256="a"*64, versions={"mlx": "0", "omlx": "0"})
    (tmp_path / "verification_quality.json").write_text(json.dumps(host))
    archive = tmp_path / study.paths(key)[1].name
    # Each layer's total lies between the single-set and all-distinct limits.
    counts = np.full((spec.layers, spec.experts), 6, dtype=np.int64)
    tv, price = np.array([0., .02, .3, .4]), np.array([0., .05, .05, .2])
    spans = [f"{i:064x}" for i in range(study.TOTAL)]
    np.savez(archive, pilot_counts=counts, critical_tv=tv, critical_penalty=price, span_sha256=spans)
    _, plan = study.controls(spec, counts, tv, price)
    files = dict.fromkeys(("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                           "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py",
                           "tokenizer.json"), "f"*64)
    files.update({p.name: study.quality.digest(p.read_bytes()) for p in [archive, *study.sources()]})
    metric = dict(vocab=spec.vocab, nll=1., kl=0., top1=study.LENGTH, cold_assignments=30,
                  cold_union=10, gate_tv=0., max_gate_tv=0.)
    rows = [{m: metric.copy() for m in study.fr.MODES} for _ in range(study.TEST)]
    report = dict(
        **host, model=spec.title, complete=True, layers=spec.layers, experts=spec.experts, top_k=spec.k,
        width=study.WIDTH, schedule=dict(offset=study.START, stride=study.STRIDE, length=study.LENGTH,
                                         pilot=study.PILOT, calibration=study.CALIBRATE, scored=study.TEST),
        gate_name=spec.gate_names[0], gate_source_sha256="b"*64, files=files,
        physical_offload_fraction=study.FRACTION if key == "glm53" else None,
        exact_forward_matches=study.TOTAL, span_sha256_le_i64=spans, plan=plan,
        control_checks=[dict(max_weight_error=0., tied_rows=0) for _ in spans],
        calibration_recount=dict(exact=4, uniform=3, parallel=2),
        spans=rows, summary=study.quality.summarize(rows, study.LENGTH))
    return key, report, archive


def test_verified_family_and_nearest_attainable_cost(bundle):
    result = audit.summarize_one(*bundle)
    assert result["native_forward_matches"] == study.TOTAL
    assert result["plan"]["calibration_target"] == 2
    assert result["plan"]["calibration_matched"] == 3  # gaps tie, prefer smaller penalty
    assert all(m["cold_union_ratio"] == 1 for m in result["comparisons"])


def test_reject_incomplete_or_inconsistent_reports(bundle):
    key, report, archive = bundle
    for change in (
        lambda r: r.update(layers=1),
        lambda r: r.update(exact_forward_matches=study.TOTAL - 1),
        lambda r: r["control_checks"][0].update(max_weight_error=.001),
        lambda r: r["spans"][-1]["paid"].update(max_gate_tv=.4),
        lambda r: r["spans"][0]["exact"].update(top1=0),
        lambda r: r["spans"][1]["parallel"].update(nll=.9),
        lambda r: r["plan"].update(uniform_penalty=.8),
        lambda r: r["calibration_recount"].update(uniform=2),
        lambda r: r["files"].update({archive.name: "0"*64}),
    ):
        modified = deepcopy(report)
        change(modified)
        with pytest.raises(ValueError):
            audit.summarize_one(key, modified, archive)


def test_disallow_calibration_span_in_evaluation_even_if_archive_hash_matches(bundle):
    key, report, archive = bundle
    with np.load(archive, allow_pickle=False) as existing:
        fields = dict(existing)
    fields["span_sha256"][-1] = fields["span_sha256"][study.PILOT]
    np.savez(archive, **fields)
    report["files"][archive.name] = study.quality.digest(archive.read_bytes())
    report["span_sha256_le_i64"] = fields["span_sha256"].tolist()
    with pytest.raises(ValueError, match="repeated"):
        audit.summarize_one(key, report, archive)


def test_recount_frozen_gates_and_check_analytic_costs():
    spec = study.Model("fixture", 1, 16, 3, 32, (), "")
    rng = np.random.default_rng(752)
    counts = rng.integers(30, 100, size=(1, 16))
    hot = study.rank_mask(counts, (spec.cap,))[0]
    tvs, gaps, inputs = [], [], []
    for _ in range(study.CALIBRATE):
        z = rng.integers(1, 9, size=(study.LENGTH, spec.experts)).astype(np.float32)
        ids = np.argpartition(-z, spec.k-1, axis=1)[:, :spec.k]
        curve = study.mg.frontier(study.fr.ordered_keys(z, ids), z, hot, spec.k)
        tvs.append(study.mg.critical_thresholds(curve, spec.experts, study.WIDTH))
        gaps.append(study.fr.penalty_thresholds(z, curve, hot, study.WIDTH))
        inputs.append([(z, z, ids)])
    tv, price = np.sort(np.concatenate(tvs)), np.sort(np.concatenate(gaps))
    roster, plan = study.controls(spec, counts, tv, price)
    assert study.check_calibration(spec, inputs, roster, plan)["parallel"] == plan["calibration_target"]
    with pytest.raises(RuntimeError, match="analytic thresholds"):
        study.check_calibration(spec, inputs, roster, dict(plan, calibration_target=0))
    for c, t, p in ((counts*0, tv, price), (counts*8, tv, price), (counts, tv, price[::-1]),
                    (counts, tv[:-1], price)):
        with pytest.raises(ValueError):
            study.controls(spec, c, t, p)
