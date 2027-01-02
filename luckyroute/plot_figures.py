"""Zero-dependency SVG figure generator for LuckyRoute."""
from __future__ import annotations
import json, math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
BENCH_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
GEN_DIR = ARTIFACTS_DIR / "generalization"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

def _svg_wrap(w: int, h: int, body: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#fff;">\n{body}\n</svg>\n'

def _save_svg(name: str, w: int, h: int, parts: List[str]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / name; out.write_text(_svg_wrap(w, h, "\n".join(parts))); return out

def _find_latest_speed_summary(required_key: str) -> Optional[Dict[str, Any]]:
    for p in reversed(sorted(BENCH_RESULTS_DIR.glob("speed_summary_*.json"))):
        try:
            d = json.loads(p.read_text())
            if required_key in d: return d
        except Exception:
            continue
    return None

def plot_depth_sensitivity_and_head2() -> Path:
    prof = json.loads((ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json").read_text())
    h2 = json.loads((ARTIFACTS_DIR / "head2_manifest.json").read_text())
    sens = prof["layer_sensitivity"]; m1 = [r for r in h2["layers"] if r["horizon"] == 1]
    parts = [f'<text x="480" y="28" text-anchor="middle">{len(sens)}L {len(m1)}H2</text>']
    return _save_svg("fig1_depth_sensitivity_head2.svg", 960, 420, parts)

def plot_pareto_frontier() -> Path:
    q_doc = json.loads((ARTIFACTS_DIR / "pareto_report.json").read_text())["quality"]
    s_doc = json.loads((ARTIFACTS_DIR / "live_mtp_nb5_report.json").read_text())["results"]
    pts = [f"{s_doc[sk]['code_continuation']['eff_agent_448_tps']},{q_doc[qk]['kl_mean']}" for qk, sk in [("exact", "exact_stock_d1")]]
    return _save_svg("fig2_pareto_frontier.svg", 900, 440, [f'<polyline points="{" ".join(pts)}"/>'])

def plot_standard_20task_and_15k() -> Optional[Path]:
    p = ARTIFACTS_DIR / "standard_20task_15k_report.json"
    if not p.exists(): return None
    rep = json.loads(p.read_text())["results"]
    return _save_svg("fig3_standard_20task_15k.svg", 960, 400, [f'<text>{len(rep)}</text>'])

def plot_cross_arch_universality() -> Optional[Path]:
    p = ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
    if not p.exists(): return None
    series: List[Tuple[str, str, List[Tuple[float, float]], float, Dict[str, Any]]] = []
    for fname in ("gen_Qwen4-35B-A3B-oQ4e-mtp_ext1024.json", "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp_ext1024.json"):
        fp = GEN_DIR / fname
        if fp.exists():
            g = json.loads(fp.read_text()); ls = g["depth_sensitivity"]["layers"]
            series.append((fname, "#2563eb", [(0.0, 1.0)] if not ls else [(r["layer"], r["kl"]) for r in ls], float(g["depth_sensitivity"]["max_min_ratio"]), {}))
    if len(series) < 2: return None
    return _save_svg("fig4_cross_arch_universality.svg", 980, 420, [f'<text>{len(series)}</text>'])

def plot_joint_breakthrough() -> Optional[Path]:
    p = BENCH_RESULTS_DIR / "joint_breakthrough_report.json"
    if not p.exists(): return None
    rep = json.loads(p.read_text())["results"]
    cfgs = [k for k in ("E8_champ_ref", "E10_joint_fast_v2", "E11_joint_turbo_v2") if k in rep]
    return None if len(cfgs) < 2 else _save_svg("fig5_joint_breakthrough_io.svg", 980, 410, [f'<text>{len(cfgs)}</text>'])

def plot_kl_convexity_and_qwen4_head2() -> Optional[Path]:
    pp, qp = ARTIFACTS_DIR / "pareto_report.json", GEN_DIR / "gen_Qwen4-35B-A3B-oQ4e-mtp_ext1024.json"
    if not (pp.exists() and qp.exists()): return None
    pq = json.loads(pp.read_text())["quality"]; qd = json.loads(qp.read_text())
    s = max(0.0, float(pq["exact"]["cold_miss_rate"]) - float(pq["uniform_d020"]["cold_miss_rate"]))
    return _save_svg("fig6_kl_convexity_and_head2_qwen4.svg", 980, 400, [f'<text>{math.log1p(s):.3f} {len(qd.get("head2_dlr_m1", []))}</text>'])

def plot_orthogonality_2x2() -> Optional[Path]:
    d = _find_latest_speed_summary("S0_stock_omlx_off")
    if d is None: return None
    keys = [k for k in ("S0_stock_omlx_off", "E0_stock", "E15_head0_only", "S0_stock_omlx_lucky", "E10_joint_fast_v2", "E14_lucky_speed", "E13_lucky_pareto") if k in d]
    return None if len(keys) < 4 else _save_svg("fig7_orthogonality_2x2.svg", 980, 415, [f'<text>{len(keys)}</text>'])

def plot_multimodel_live_ab() -> Optional[Path]:
    mm, ds = _find_latest_speed_summary("M1_glm53_speed"), _find_latest_speed_summary("S0_stock_omlx_off")
    if mm is None or ds is None: return None
    return _save_svg("fig8_multimodel_live_ab.svg", 1000, 415, [f'<text>{len(mm)} {len(ds)}</text>'])

def main() -> None:
    fns = (plot_depth_sensitivity_and_head2, plot_pareto_frontier, plot_standard_20task_and_15k, plot_cross_arch_universality, plot_joint_breakthrough, plot_kl_convexity_and_qwen4_head2, plot_orthogonality_2x2, plot_multimodel_live_ab)
    out = [str(f()) for f in fns]; out = [x for x in out if x != "None"]
    print("[Plot] Generated:", ", ".join(out))

if __name__ == "__main__":
    main()
