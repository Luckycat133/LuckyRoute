"""Recompute scenario tables and check the archived synthetic CPU timings in the controller note."""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_unified_vnext as sim  # type: ignore

EXPECTED_FAMILIES = (
    "DeepSeek-V4.1",
    "GLM-5.3-Flash",
    "Mistral-5-Nano",
    "Mistral-5-Flash",
    "Qwen4-35B",
)
EXPECTED_REGIMES = (
    "cold_start",
    "warm_coding",
    "topic_switch",
    "verbatim_burst",
)
SCENARIOS = ("archived", "linear", "no_suffix", "equal_cache", "width_only")
STRATEGIES = (
    "exact_baseline",
    "static_calibrated_luckyroute",
    "zero_shot_online_clique",
    "unified_online_burst_tree",
)
ONLINE_STRATEGIES = ("zero_shot_online_clique",)
METRICS = ("throughput_tps", "speedup_vs_static", "speedup_vs_exact", "ssd_mb_per_tok")

SummaryRow = Tuple[str, float, float, float, int, int, int]


def _require_finite_positive(val: Any, label: str) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
        raise ValueError(f"Non-positive or non-finite {label}: {val!r}")
    return float(val)


def compute_scenario_summary(archive_path: Path | None = None) -> Tuple[List[SummaryRow], List[str]]:
    src_path = archive_path or (ROOT / "benchmarks" / "results" / "unified_vnext_sim.json")
    archive = json.loads(src_path.read_text(encoding="utf-8"))
    families = list(archive.get("families_evaluated", []))
    regimes = list(archive.get("regimes_evaluated", []))
    if tuple(families) != EXPECTED_FAMILIES:
        raise ValueError(f"Families drift: got {families!r}, expected {EXPECTED_FAMILIES!r}")
    if tuple(regimes) != EXPECTED_REGIMES:
        raise ValueError(f"Regimes drift: got {regimes!r}, expected {EXPECTED_REGIMES!r}")

    hist_cells: Dict[str, Any] = archive["cross_model_results"]
    anchors = sim.load_real_model_anchors(ROOT)
    baseline_exact: Dict[Tuple[str, str], float] = {}
    baseline_static: Dict[Tuple[str, str], float] = {}
    rows: List[SummaryRow] = []
    lines: List[str] = []

    for scenario in SCENARIOS:
        ratios: List[float] = []
        pos = tied = neg = 0
        for f_idx, fam in enumerate(families):
            for r_idx, reg in enumerate(regimes):
                seed = 42 + 101 * f_idx + 19 * r_idx
                strats = sim.evaluate_cell(fam, reg, anchors[fam], n_steps=80, seed=seed, scenario=scenario)["strategies"]
                hist_strats = hist_cells[fam]["regimes"][reg]["strategies"]
                for s_name in STRATEGIES:
                    cur = strats[s_name]
                    if scenario == "archived":
                        old = hist_strats[s_name]
                        for metric in METRICS:
                            if cur[metric] != old[metric]:
                                raise ValueError(f"{fam}/{reg}/{s_name}.{metric}: {cur.get(metric)!r} != {old.get(metric)!r}")
                exact_tps = _require_finite_positive(strats["exact_baseline"]["throughput_tps"], f"{scenario}/{fam}/{reg}/exact_baseline")
                static_tps = _require_finite_positive(strats["static_calibrated_luckyroute"]["throughput_tps"], f"{scenario}/{fam}/{reg}/static")
                key = (fam, reg)
                if scenario == "archived":
                    baseline_exact[key], baseline_static[key] = exact_tps, static_tps
                else:
                    if exact_tps != baseline_exact[key] or static_tps != baseline_static[key]:
                        raise ValueError(f"Baseline drift in {scenario}/{fam}/{reg}")
                unified = strats["unified_online_burst_tree"]
                ratio = _require_finite_positive(unified["speedup_vs_static"], f"{scenario}/{fam}/{reg}/speedup_vs_static")
                _require_finite_positive(unified["speedup_vs_exact"], f"{scenario}/{fam}/{reg}/speedup_vs_exact")
                ratios.append(ratio)
                delta = unified["paired_tps_delta_vs_static"]
                if delta > 0:
                    pos += 1
                elif delta < 0:
                    neg += 1
                else:
                    tied += 1
                if scenario == "width_only":
                    for o_name in ONLINE_STRATEGIES:
                        if strats[o_name]["throughput_tps"] != static_tps:
                            raise ValueError(f"width_only drift for {o_name} in {fam}/{reg}")
        geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        row: SummaryRow = (scenario, geomean, min(ratios), max(ratios), pos, tied, neg)
        rows.append(row)
        lines.append(f"{scenario:12s} geomean={geomean:.3f} min={min(ratios):.3f} max={max(ratios):.3f} pos={pos} tied={tied} neg={neg}")
    return rows, lines


FAMILY_LABELS = (
    "DeepSeek-V4.1",
    "GLM-5.3-Flash",
    "NemoChonk-Nano-95B",
    "Scaled profile",
    "Qwen4-35B-A3B",
)
SCENARIO_LABELS = (
    "All assumptions",
    "Chain only",
    "No suffix match",
    "Matched inputs",
    "Width only",
)


def _extract_rows(tex: str, label: str, table_name: str) -> list[list[str]]:
    marker = f"\\label{{{label}}}"
    parts = tex.split(marker)
    if len(parts) != 2:
        raise ValueError(f"{table_name}: expected 1 occurrence of {marker}, got {len(parts) - 1}")
    body = parts[1].split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows: list[list[str]] = []
    for line in body.splitlines():
        if "&" not in line:
            continue
        cleaned = re.sub(r"\\\\\s*$", "", line.strip()).replace("$", "").replace("\\times", "")
        rows.append([c.strip() for c in cleaned.split("&")])
    return rows


def verify_tables(tex: str, archive: dict, summary: list[tuple]) -> None:
    """Verify unified cross-model and scenario sensitivity LaTeX tables."""
    t1_rows = _extract_rows(tex, "tab:unified_cross_model", "tab:unified_cross_model")
    cross = archive["cross_model_results"]
    expected_t1: list[list[str]] = []
    for fam, label in zip(EXPECTED_FAMILIES, FAMILY_LABELS):
        fam_block = cross[fam]["regimes"]
        for idx, reg in enumerate(EXPECTED_REGIMES):
            st = fam_block[reg]["strategies"][STRATEGIES[-1]]
            lo, hi = st["speedup_vs_exact_ci95"]
            vals = [f"{fam_block[reg]['strategies'][s]['throughput_tps']:.2f}" for s in STRATEGIES]
            expected_t1.append([
                label if idx == 0 else "",
                reg.replace("_", " ").title(),
                *vals,
                f"{st['speedup_vs_exact']:.2f} [{lo:.2f}, {hi:.2f}]",
                f"{st['speedup_vs_static']:.2f}",
                f"{st['ssd_mb_per_tok']:.1f} ({st['ssd_reduction_vs_exact']:.1f})",
            ])
    if len(t1_rows) != len(expected_t1):
        raise ValueError(f"tab:unified_cross_model: expected {len(expected_t1)} rows, got {len(t1_rows)}")
    for i, (got, exp) in enumerate(zip(t1_rows, expected_t1)):
        if [c.strip() for c in got] != [c.strip() for c in exp]:
            raise ValueError(f"tab:unified_cross_model row {i} mismatch: got {got}, expected {exp}")
    t2_rows = _extract_rows(tex, "tab:scenario_sensitivity", "tab:scenario_sensitivity")
    if len(summary) != len(SCENARIOS) or len(t2_rows) != len(SCENARIOS):
        raise ValueError(f"tab:scenario_sensitivity: expected {len(SCENARIOS)} rows, got summary={len(summary)} tex={len(t2_rows)}")
    by_name = {row[0]: row for row in summary}
    if len(by_name) != len(summary):
        raise ValueError("tab:scenario_sensitivity: duplicate scenario in summary")
    expected_t2 = [
        [label, f"{by_name[name][1]:.3f}", f"{by_name[name][2]:.3f}", f"{by_name[name][3]:.3f}", f"{by_name[name][4]}/{by_name[name][5]}/{by_name[name][6]}"]
        for name, label in zip(SCENARIOS, SCENARIO_LABELS)
    ]
    for i, (got, exp) in enumerate(zip(t2_rows, expected_t2)):
        if [c.strip() for c in got] != [c.strip() for c in exp]:
            raise ValueError(f"tab:scenario_sensitivity row {i} mismatch: got {got}, expected {exp}")


def _median(data: dict, series_key: str, median_key: str, n: int) -> float:
    vals = data.get(series_key)
    if not isinstance(vals, list) or len(vals) != n:
        raise ValueError(f"{series_key}: expected {n} values, got {vals!r}")
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{series_key}: invalid sample {v!r}")
    med = statistics.median(vals)
    if data.get(median_key) != med:
        raise ValueError(f"{median_key}: got {data.get(median_key)!r}, expected {med!r}")
    return med


def _check_choices(choices: object, label: str) -> None:
    if not isinstance(choices, list) or len(choices) != 39:
        raise ValueError(f"{label} choices: expected 39 IDs, got {choices!r}")
    for cid in choices:
        if isinstance(cid, bool) or not isinstance(cid, int) or not (0 <= cid < 46):
            raise ValueError(f"{label} choice out of [0, 46): {cid!r}")


def verify_timings(tex: str, controller: dict, cuts: dict) -> None:
    """Verify capacity and cut timing LaTeX tables against calibration dicts."""
    cap_rows = _extract_rows(tex, "tab:capacity_timing", "tab:capacity_timing")
    cut_rows = _extract_rows(tex, "tab:cut_timing", "tab:cut_timing")
    meta = controller.get("meta", {})
    if meta.get("frames_shape") != [24, 40, 8, 384] or meta.get("topk") != 6 or meta.get("num_paired_rounds") != 12:
        raise ValueError(f"controller meta mismatch: {meta!r}")
    parity, traj = controller.get("parity", {}), controller.get("trajectories", {})
    variants = ("scalar_bisection", "scalar_active", "tiled_active")
    cap_meds = {}
    for mode in ("entropy_true", "entropy_false"):
        mp, mt = parity.get(mode, {}), traj.get(mode, {})
        for k in ("caps_exact_sb_sa", "caps_exact_sa_ta", "deltas_exact_sb_sa", "deltas_exact_sa_ta"):
            if mp.get(k) is not True:
                raise ValueError(f"{mode} parity {k} is not True")
        d_sb, d_sa = mp.get("c_cont_max_diff_sb_sa"), mp.get("c_cont_max_diff_sa_ta")
        if isinstance(d_sb, bool) or not isinstance(d_sb, (int, float)) or not math.isfinite(d_sb) or not (0 <= d_sb < 4e-11):
            raise ValueError(f"{mode} c_cont_max_diff_sb_sa out of bounds: {d_sb!r}")
        if d_sa != 0 or isinstance(d_sa, bool):
            raise ValueError(f"{mode} c_cont_max_diff_sa_ta != 0: {d_sa!r}")
        if mt.get("unit") != "us_per_step":
            raise ValueError(f"{mode} unit mismatch: {mt.get('unit')!r}")
        cap_meds[mode] = {v: f"{_median(mt[v], 'us', 'median_us', 12) / 1000.0:.2f}" for v in variants}
    exp_cap = [["Bisection", cap_meds["entropy_true"]["scalar_bisection"], cap_meds["entropy_false"]["scalar_bisection"]],
               ["Active", cap_meds["entropy_true"]["scalar_active"], cap_meds["entropy_false"]["scalar_active"]],
               ["Batched", cap_meds["entropy_true"]["tiled_active"], cap_meds["entropy_false"]["tiled_active"]]]
    if cap_rows != exp_cap:
        raise ValueError(f"tab:capacity_timing mismatch: got {cap_rows!r}, expected {exp_cap!r}")
    iso = controller.get("isolated_solver", {})
    for eta in ("eta_0.14", "eta_3.0"):
        entry = iso.get(eta, {})
        if entry.get("n_cases") != 64:
            raise ValueError(f"{eta} n_cases != 64")
        old_m = _median(entry, "old_us", "old_median_us", 12)
        new_m = _median(entry, "new_us", "new_median_us", 12)
        span_txt = f"{old_m:.2f} to {new_m:.2f}"
        if span_txt not in tex:
            raise ValueError(f"{eta} phrasing mismatch: {span_txt!r}")
    if cuts.get("shape") != [64, 39, 46]:
        raise ValueError(f"cuts shape mismatch: {cuts.get('shape')!r}")
    slices, spans, exp_cut = cuts.get("slices", {}), (4, 8, 12, 16, 32, 64), []
    for s in spans:
        sd = slices.get(str(s), {})
        nd = sd.get("choose_nested", {})
        n_med = _median(nd, "ms", "median_ms", 6)
        n_choices = nd.get("choices")
        _check_choices(n_choices, f"S={s} choose_nested")
        if s <= 12:
            cd = sd.get("choose", {})
            c_med = _median(cd, "ms", "median_ms", 6)
            c_choices = cd.get("choices")
            _check_choices(c_choices, f"S={s} choose")
            if c_choices != n_choices:
                raise ValueError(f"S={s} choices differ between choose and choose_nested")
            c_str = f"{c_med:.2f}"
        else:
            if "choose" in sd:
                raise ValueError(f"Unexpected enumeration for {s} spans")
            c_str = "---"
        exp_cut.append([str(s), c_str, f"{n_med:.2f}"])
    if cut_rows != exp_cut:
        raise ValueError(f"tab:cut_timing mismatch: got {cut_rows!r}, expected {exp_cut!r}")


def _check_diagnostic_cells(tex: str, profiles: dict, clique: dict) -> None:
    def _fmt(metric: dict, pct: bool) -> str:
        m, ci = metric["mean"], metric["ci95"]
        if not (isinstance(ci, (list, tuple)) and len(ci) == 2):
            raise ValueError("invalid ci95")
        if type(m) not in (int, float) or not (math.isfinite(m) and 0.0 <= m <= 1.0):
            raise ValueError("invalid metric mean")
        for v in ci:
            if type(v) not in (int, float) or not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError("invalid ci95 bound")
        s = f"{m * 100.0:.2f}\\%" if pct else f"{m * 100.0:.2f}"
        return f"{s} [{ci[0] * 100.0:.2f}, {ci[1] * 100.0:.2f}]"

    p_specs = [
        ("DeepSeek-V4.1", "DeepSeek-V4.1"),
        ("GLM-5.3-Flash", "GLM-5.3-Flash"),
        ("NemoChonk-Nano-95B (f{=}0.48)", "Mistral-5-Nano"),
        ("NemoChonk-Nano-95B (f{=}0.72)", "Mistral-5-Nano-HighResidency"),
        ("Qwen4-35B-A3B", "Qwen4-35B"),
    ]
    exp_profiles = [
        [
            lbl,
            str(int(profiles[k]["n_layers"])),
            f"{float(profiles[k]['spearman_rho']):.4f}",
            f"{float(profiles[k]['log_pearson_r']):.4f}",
            f"{float(profiles[k]['measured_max_min_ratio']):.2f}",
        ]
        for lbl, k in p_specs
    ]
    got_profiles = _extract_rows(tex, "tab:zeroshot_proxy", "profiles")
    if got_profiles != exp_profiles:
        raise ValueError(f"profiles mismatch: {got_profiles!r} != {exp_profiles!r}")

    c_specs = [
        ("LFU", "lfu", False),
        ("LRU", "lru", False),
        ("Eviction only", "co_activation_clique_evict_only", False),
        ("Full", "co_activation_clique_cache", True),
    ]
    exp_cliques = [
        [
            lbl,
            _fmt(clique[k]["demand_miss_rate"], False),
            _fmt(clique[k]["post_switch_miss_rate"], False),
            _fmt(clique[k]["prefetch_window_precision"], True) if pct else "---",
        ]
        for lbl, k, pct in c_specs
    ]
    got_cliques = _extract_rows(tex, "tab:clique_ablation", "cliques")
    if got_cliques != exp_cliques:
        raise ValueError(f"cliques mismatch: {got_cliques!r} != {exp_cliques!r}")


def verify_diagnostics(tex: str, archive: dict, *, replay_clique: bool = True) -> None:
    """Verify zero-shot sensitivity diagnostics and planted-clique ablation table."""
    old_profile = sim.evaluate_zero_shot_sensitivity_all_models(ROOT)
    expected_old = archive.get("zero_shot_sensitivity_proxy_validation")
    if old_profile != expected_old:
        raise ValueError("zero_shot_sensitivity_proxy_validation mismatch")

    matched_profile = sim.evaluate_zero_shot_sensitivity_all_models(ROOT, matched=True)
    if set(matched_profile.keys()) != set(expected_old.keys()):
        raise ValueError("matched profile keys mismatch")

    for key, old_rec in expected_old.items():
        cur_rec = matched_profile[key]
        if key != "Mistral-5-Nano-HighResidency" and cur_rec != old_rec:
            raise ValueError(f"unmatched profile changed for {key}")

    clique = archive.get("planted_clique_eviction_ablation")
    if not isinstance(clique, dict) or clique.get("n_seeds") != 10:
        raise ValueError("planted_clique_eviction_ablation must have n_seeds == 10")

    if archive.get("confidence_level") != 0.95 or archive.get("bootstrap_resamples") != 1000:
        raise ValueError("confidence level or resample count mismatch")

    _check_diagnostic_cells(tex, matched_profile, clique)
    if replay_clique:
        replayed = sim.run_multiseed_clique_ablation(n_seeds=10)
        if replayed != clique:
            raise ValueError("planted_clique_eviction_ablation replay mismatch")


def main() -> None:
    rows, lines = compute_scenario_summary()
    for line in lines:
        print(line)
    source = ROOT / "docs" / "paper" / "SECTION_ONLINE_AND_BURST.tex"
    archive = ROOT / "benchmarks" / "results" / "unified_vnext_sim.json"
    tex, data = source.read_text(), json.loads(archive.read_text())
    verify_tables(tex, data, rows)
    verify_diagnostics(tex, data)
    results = ROOT / "benchmarks" / "results"
    controller = json.loads((results / "capacity_updates.json").read_text())
    cuts = json.loads((results / "staging_cut_times.json").read_text())
    verify_timings(tex, controller, cuts)
    print("Verified simulation, sensitivity, matched layer profiles, ten-seed cache replay and both CPU timing tables.")


if __name__ == "__main__":
    main()
