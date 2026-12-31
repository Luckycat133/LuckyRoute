import copy
import json
import math

import pytest

from scripts import audit_unified_scenarios as audit


def _load_inputs():
    tex = (audit.ROOT / "docs/paper/SECTION_ONLINE_AND_BURST.tex").read_text(encoding="utf-8")
    controller = json.loads((audit.ROOT / "benchmarks/results/capacity_updates.json").read_text(encoding="utf-8"))
    cuts = json.loads((audit.ROOT / "benchmarks/results/staging_cut_times.json").read_text(encoding="utf-8"))
    return tex, controller, cuts


def test_verify_timings_clean():
    tex, controller, cuts = _load_inputs()
    audit.verify_timings(tex, controller, cuts)


def test_verify_timings_rejects_mutated_median_ms():
    tex, controller, cuts = _load_inputs()
    mutated_cuts = copy.deepcopy(cuts)
    mutated_cuts["slices"]["4"]["choose_nested"]["median_ms"] = 999.99
    with pytest.raises(ValueError):
        audit.verify_timings(tex, controller, mutated_cuts)


def test_verify_timings_rejects_nan_sample():
    tex, controller, cuts = _load_inputs()
    mutated_controller = copy.deepcopy(controller)
    mutated_controller["trajectories"]["entropy_true"]["scalar_bisection"]["us"][0] = math.nan
    with pytest.raises(ValueError):
        audit.verify_timings(tex, mutated_controller, cuts)


def test_verify_timings_rejects_row_tamper_and_missing_label():
    tex, controller, cuts = _load_inputs()
    tampered_tex = tex.replace("Bisection &", "RenamedRow &", 1)
    with pytest.raises(ValueError):
        audit.verify_timings(tampered_tex, controller, cuts)
    dropped_tex = tex.replace("tab:capacity_timing", "tab:dropped_label", 1)
    with pytest.raises(ValueError):
        audit.verify_timings(dropped_tex, controller, cuts)


def test_verify_timings_rejects_parity_false_and_s4_mismatch():
    tex, controller, cuts = _load_inputs()
    bad_controller = copy.deepcopy(controller)
    bad_controller["parity"]["entropy_true"]["caps_exact_sb_sa"] = False
    with pytest.raises(ValueError):
        audit.verify_timings(tex, bad_controller, cuts)
    bad_cuts = copy.deepcopy(cuts)
    bad_cuts["slices"]["4"]["choose"]["choices"][0] ^= 1
    with pytest.raises(ValueError):
        audit.verify_timings(tex, controller, bad_cuts)


def test_verify_diagnostics_real_inputs_and_mutations(monkeypatch):
    tex_path = audit.ROOT / "docs/paper/SECTION_ONLINE_AND_BURST.tex"
    archive_path = audit.ROOT / "benchmarks/results/unified_vnext_sim.json"
    tex = tex_path.read_text()
    archive = json.loads(archive_path.read_text())
    audit.verify_diagnostics(tex, archive, replay_clique=False)
    for lit in ("0.9611", "54.29", "7.13"):
        assert lit in tex
        bad_tex = tex.replace(lit, "BAD")
        with pytest.raises(ValueError):
            audit.verify_diagnostics(bad_tex, archive, replay_clique=False)
    bad_archive = copy.deepcopy(archive)
    bad_archive["zero_shot_sensitivity_proxy_validation"]["DeepSeek-V4.1"]["spearman_rho"] = 0.0
    with pytest.raises(ValueError):
        audit.verify_diagnostics(tex, bad_archive, replay_clique=False)
    monkeypatch.setattr(audit.sim, "run_multiseed_clique_ablation", lambda *a, **kw: {})
    with pytest.raises(ValueError):
        audit.verify_diagnostics(tex, archive, replay_clique=True)


@pytest.mark.parametrize("case", ["weight", "length", "order", "ratio", "meta"])
def test_matched_profiles_and_drift(tmp_path, case):
    src_dir = audit.ROOT / "artifacts/generalization"
    names = (
        "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_ext1024_r048.json",
        "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_ext1024_r072.json",
    )
    folder = tmp_path / "gen"
    folder.mkdir()
    for name in names:
        (folder / name).write_text((src_dir / name).read_text())
    matched = audit.sim._matched_profiles(folder)
    assert len(matched) == 2
    high_path = folder / names[1]
    d = json.loads(high_path.read_text())
    if case == "weight":
        d["model_dir"] = "different"
    elif case == "length":
        d["n_eval_tokens"] = 256
    elif case == "order":
        d["depth_sensitivity"]["layers"][1]["decoder_block_idx"] = 0
    elif case == "ratio":
        d["depth_sensitivity"]["max_min_ratio"] = 0.0
    elif case == "meta":
        d["meta"]["topk"] = 2
    high_path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        audit.sim._matched_profiles(folder)
