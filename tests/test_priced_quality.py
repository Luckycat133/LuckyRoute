"""No live model. Exercise re-encoding, competing policies and report validation."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import priced_quality as study
from scripts import replay_priced as replay, summarize_priced as audit

Q = study.quality


def test_mixture_is_an_exact_combined_loss_and_recovery_is_free():
    plan, (masks, penalties) = study.setup()
    rng = np.random.default_rng(347)
    z = rng.normal(size=(24, 384)).astype(np.float32)
    g = rng.random(z.shape, dtype=np.float32) + .001
    hot = masks[3]
    native = study.mg._top(np, z, 6)
    aug = replay.price.mixture_keys(z, g, hot, 6)
    np.testing.assert_array_equal(np.sort(study.mg._top(np, aug, 6)), np.sort(native))
    rows = {mode: study.route(np, mode, z, g, hot, penalties[3], 0., 0., plan=plan)
            for mode in study.MODES}
    for mode, ids in rows.items():
        assert ids.shape == (24, 6)
        if mode != "strong_adjusted":
            assert np.all(np.diff(np.take_along_axis(z, ids, axis=1), axis=1) <= 0)
        assert np.all(np.diff(np.sort(ids), axis=1) > 0)
        def loss(a):
            return (np.take_along_axis(a, native, -1).sum(1, dtype=float) -
                    np.take_along_axis(a, ids, -1).sum(1, dtype=float))
        retained = np.take_along_axis(study.mg.membership(ids, 384), native, -1)
        mass = np.take_along_axis(g, native, -1)
        omitted = ((~retained)*mass).sum(1)/mass.sum(1)
        np.testing.assert_allclose(loss(aug), loss(z)+omitted, atol=1.e-6)
    np.testing.assert_array_equal(np.sort(rows["strong_adjusted"]), np.sort(rows["strong_ordered"]))
    for base, cand in (("cache_prior", "cache_recover"), ("uniform", "uniform_recover"),
                       ("strong_ordered", "strong_recover")):
        def union(mode):
            return study.mg.visible_prefix(rows[mode], 384, 8) & ~hot
        np.testing.assert_array_equal(union(cand), union(base))
        assert np.all(np.take_along_axis(z, rows[cand], -1).sum(1)+1.e-6 >=
                      np.take_along_axis(z, rows[base], -1).sum(1))


def test_shortlist_exact_on_arbitrary_input_and_all_policies():
    rng = np.random.default_rng(693)
    z = rng.integers(-3, 5, (32, 39)).astype(np.float32)
    g = rng.random(z.shape, dtype=np.float32) + .001
    h = np.arange(z.shape[1]) % 3 == 0
    top = study.mg._top
    ids = np.column_stack([top(np, z, 6), top(np, np.where(h, z, -np.inf), 6)]).astype(np.uint16)
    compressed = (ids, *(np.take_along_axis(v, ids, -1) for v in (z, g)))
    z2, g2 = replay.decode(*compressed, h)
    plan, _ = study.setup()
    for method in replay.MODES:
        d1 = replay.decide(np, method, z, g, h, plan["prices"])
        d2 = replay.decide(np, method, z2, g2, h, plan["prices"])
        np.testing.assert_array_equal(d1.ids, d2.ids)
    with pytest.raises(ValueError, match="shortlist"):
        replay.decode(np.flip(ids, axis=1), *compressed[1:], h)


def test_critical_rents_with_ties_and_repetition():
    n = 32
    keys = np.tile(np.arange(12, dtype=np.float32), (n, 1))
    gates = np.ones_like(keys)
    hot = np.arange(12) < 6
    for mode in replay.OMIT:
        critical = replay.critical(keys, gates, hot, mode)
        assert len(critical) == 24
        for target in (0, 5, 12, 24, 36):
            fee, predicted = replay.threshold(critical, target)
            result = replay.decide(np, mode, keys, gates, hot, {mode: fee})
            assert replay.union(result.ids, hot) == predicted == (0 if target < 12 else 24)
    with pytest.raises(ValueError):
        replay.threshold(np.array([np.inf]), 1)


def test_synthetic_report_controls():
    # Shape fixture only. No test result is emitted to the benchmark directory.
    primary = json.loads(audit.PRIMARY.read_text())
    report = copy.deepcopy(primary)
    plan, (mask, _) = study.setup()
    for file in (Path(Q.__file__), Path(Q.mass_guard.__file__),
                 audit.ROOT / "scripts/replay_verification.py", *study.inputs()):
        report["files"][file.name] = Q.digest(file.read_bytes())
    report["files"] = {k: v for k, v in report["files"].items()
                       if k in {f.name for f in study.inputs()} | {
                           Q.GRID.name, Q.PROFILE.name, Q.HEAD.name, Q.THRESHOLDS.name,
                           "verification_quality.py", "mass_guard.py", "replay_verification.py",
                           "config.json", "tokenizer.json", "model.safetensors.index.json"}}
    report.update(fixed_key_matching=plan, layout_for=study.LAYOUT,
                  span_sha256_le_i64=[Q.digest(str(i).encode()) for i in range(16)],
                  extra_masks_sha256_u8={"boost": Q.digest(mask.tobytes())})
    report["span_schedule"]["offset"] = study.START
    report["spans"] = [{name: dict(row["exact"]) for name in study.MODES} for row in primary["spans"]]
    report["summary"] = Q.summarize(report["spans"], replay.LENGTH)
    out = audit.summarize(report)
    assert out["positions"] == 8192
    assert out["comparisons"]["mass_vs_single_mass"]["cold_union_ratio"] == 1.
    for field in ("files", "fixed_key_matching", "extra_masks_sha256_u8", "layout_for"):
        with pytest.raises(ValueError):
            audit.summarize(dict(report, **{field: {}}))
