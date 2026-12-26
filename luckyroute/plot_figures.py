"""Zero-dependency publication-grade SVG figure generator for LuckyRoute."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path("/Users/Shared/projects/LuckyRoute")
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
BENCH_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
GEN_DIR = ARTIFACTS_DIR / "generalization"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def _svg_wrap(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif; background:#ffffff;">\n'
        f"{body}\n</svg>\n"
    )


def plot_depth_sensitivity_and_head2() -> Path:
    """Fig 1: 40-layer 238x KL Sensitivity Decay + Head 2 Co-Design F1 Jump."""
    prof = json.loads((ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json").read_text())
    h2 = json.loads((ARTIFACTS_DIR / "head2_manifest.json").read_text())

    sens = prof["layer_sensitivity"]
    m1_rows = [r for r in h2["layers"] if r["horizon"] == 1]

    W, H = 960, 420
    parts: List[str] = []
    parts.append('<text x="480" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
                 'LuckyRoute on DeepSeek-V4.1 (40L, 384E): 238× Depth-Sensitivity Decay &amp; Head 2 Co-Design Synergy</text>')

    # Left panel: Log-scale KL sensitivity per layer (L00..L39)
    lx, ly, lw, lh = 70, 58, 390, 295
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Layer-Wise Routing KL Sensitivity (log scale, δ=0.35)</text>')

    log_min, log_max = math.log10(0.0002), math.log10(0.12)
    for val in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]:
        yy = ly + lh - (math.log10(val) - log_min) / (log_max - log_min) * lh
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{val:g}</text>')

    pts = []
    for row in sens:
        l = row["layer"]  # noqa: E741
        kl = max(row["measured_kl_d035"], 0.00025)
        xx = lx + 12 + (l / 39.0) * (lw - 24)
        yy = ly + lh - (math.log10(kl) - log_min) / (log_max - log_min) * lh
        pts.append((xx, yy, l, kl))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
    parts.append(f'<polyline points="{poly}" fill="none" stroke="#dc2626" stroke-width="2.4"/>')
    for x, y, l, kl in pts:  # noqa: E741
        color = "#b91c1c" if l < 12 else ("#d97706" if l < 20 else "#059669")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')

    # Annotations
    parts.append(f'<text x="{pts[1][0]+8:.1f}" y="{pts[1][1]+4:.1f}" font-size="10.5" font-weight="600" fill="#991b1b">L01: 0.0761 (protect)</text>')
    parts.append(f'<text x="{pts[39][0]-8:.1f}" y="{pts[39][1]-10:.1f}" text-anchor="end" font-size="10.5" font-weight="600" fill="#047857">L39: 0.00032 (238× lower)</text>')
    for l in [0, 8, 16, 24, 32, 39]:  # noqa: E741
        xx = lx + 12 + (l / 39.0) * (lw - 24)
        parts.append(f'<text x="{xx:.1f}" y="{ly + lh + 16}" text-anchor="middle" font-size="10" fill="#4b5563">L{l:02d}</text>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly + lh + 34}" text-anchor="middle" font-size="11" fill="#374151">Transformer Layer Index</text>')

    # Right panel: Head 2 m=1 F1 (Zero-Shot All vs DirectLogitRes All vs Co-Design Surviving)
    rx, ry, rw, rh = 525, 58, 400, 295
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) Head 2 (m=1) Lookahead F1: All Misses vs Co-Design Filtered</text>')

    for pct in [20, 40, 60, 80, 100]:
        yy = ry + rh - ((pct - 15) / 85.0) * rh
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{pct}%</text>')

    def to_xy(src: int, f1: float) -> Tuple[float, float]:
        xx = rx + 12 + (src / 38.0) * (rw - 24)
        yy = ry + rh - ((f1 * 100.0 - 15.0) / 85.0) * rh
        return xx, max(ry + 4, min(ry + rh - 4, yy))

    zs_pts = " ".join(f"{to_xy(r['src_layer'], r['zs_f1'])[0]:.1f},{to_xy(r['src_layer'], r['zs_f1'])[1]:.1f}" for r in m1_rows)
    hyb_pts = " ".join(f"{to_xy(r['src_layer'], r['tr_f1'])[0]:.1f},{to_xy(r['src_layer'], r['tr_f1'])[1]:.1f}" for r in m1_rows)
    cod_pts = " ".join(f"{to_xy(r['src_layer'], r['surv_d020_tr_f1'])[0]:.1f},{to_xy(r['src_layer'], r['surv_d020_tr_f1'])[1]:.1f}" for r in m1_rows)

    parts.append(f'<polyline points="{zs_pts}" fill="none" stroke="#9ca3af" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'<polyline points="{hyb_pts}" fill="none" stroke="#2563eb" stroke-width="2.0"/>')
    parts.append(f'<polyline points="{cod_pts}" fill="none" stroke="#059669" stroke-width="2.5"/>')

    # Legend (dynamically computed from head2_manifest.json)
    zs_avg = sum(r["zs_f1"] for r in m1_rows) / max(len(m1_rows), 1) * 100.0
    tr_avg = sum(r["tr_f1"] for r in m1_rows) / max(len(m1_rows), 1) * 100.0
    cod_avg = sum(r["surv_d020_tr_f1"] for r in m1_rows) / max(len(m1_rows), 1) * 100.0
    ver = str(h2.get("version", ""))
    tr_lbl = f"Head 2 DLR All ({tr_avg:.1f}%)" if "dlr" in ver else f"Rank-32 Hidden All ({tr_avg:.1f}%)"
    parts.append(f'<rect x="{rx+14}" y="{ry+10}" width="225" height="60" fill="#ffffff" fill-opacity="0.9" stroke="#e5e7eb" rx="4"/>')
    parts.append(f'<line x1="{rx+22}" y1="{ry+24}" x2="{rx+42}" y2="{ry+24}" stroke="#9ca3af" stroke-width="2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{rx+48}" y="{ry+28}" font-size="10" fill="#374151">Zero-Shot All ({zs_avg:.1f}% avg)</text>')
    parts.append(f'<line x1="{rx+22}" y1="{ry+41}" x2="{rx+42}" y2="{ry+41}" stroke="#2563eb" stroke-width="2"/>')
    parts.append(f'<text x="{rx+48}" y="{ry+45}" font-size="10" fill="#1d4ed8">{tr_lbl}</text>')
    parts.append(f'<line x1="{rx+22}" y1="{ry+58}" x2="{rx+42}" y2="{ry+58}" stroke="#059669" stroke-width="2.5"/>')
    parts.append(f'<text x="{rx+48}" y="{ry+62}" font-size="10" font-weight="600" fill="#047857">Co-Design Filtered ({cod_avg:.1f}% avg)</text>')

    for l in [0, 8, 16, 24, 32, 38]:  # noqa: E741
        xx = rx + 12 + (l / 38.0) * (rw - 24)
        parts.append(f'<text x="{xx:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="10" fill="#4b5563">L{l:02d}</text>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry + rh + 34}" text-anchor="middle" font-size="11" fill="#374151">Source Layer Index (L → L+1)</text>')

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "fig1_depth_sensitivity_head2.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_pareto_frontier() -> Path:
    """Fig 2: Quality (KL Divergence) vs Real Live Decode Speed (tok/s) Pareto Frontier."""
    q_doc = json.loads((ARTIFACTS_DIR / "pareto_report.json").read_text())["quality"]
    s_doc = json.loads((ARTIFACTS_DIR / "live_mtp_nb5_report.json").read_text())["results"]

    W, H = 900, 440
    px, py, pw, ph = 80, 62, 780, 305
    parts: List[str] = []
    parts.append('<text x="450" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
                 'Quality vs. Speed Pareto Frontier (475GB DeepSeek-V4.1 on 192GB M2 Ultra, Fused nb=5)</text>')
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')

    x_min, x_max = 15.0, 68.0
    y_min, y_max = -0.015, 0.38

    def xy(tps: float, kl: float) -> Tuple[float, float]:
        xx = px + (tps - x_min) / (x_max - x_min) * pw
        yy = py + ph - (kl - y_min) / (y_max - y_min) * ph
        return xx, yy

    for t in [20, 30, 40, 50, 60]:
        xx, _ = xy(t, 0.0)
        parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{xx:.1f}" y="{py+ph+18}" text-anchor="middle" font-size="11" fill="#4b5563">{t} tok/s</text>')
    for k in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        _, yy = xy(20.0, k)
        parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{px-10}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#4b5563">{k:.2f}</text>')

    parts.append(f'<text x="{px + pw/2}" y="{py+ph+42}" text-anchor="middle" font-size="12" font-weight="600" fill="#1f2937">Live Decode Throughput (tok/s, higher is better →)</text>')
    parts.append(f'<text x="22" y="{py + ph/2}" text-anchor="middle" font-size="12" font-weight="600" fill="#1f2937" transform="rotate(-90 22 {py + ph/2})">Full-Vocab Next-Token KL Divergence (lower is better)</text>')

    # Uniform ablation curve
    unif_pts = [
        ("exact", "exact_stock_d1", "Kernels Only (19.2)"),
        ("uniform_d020", "uniform_d020_h2", "Uniform Penalty (δ=0.20)"),
        ("uniform_d040", "uniform_d040_h2", "Uniform Penalty (δ=0.40)"),
    ]
    u_coords = [xy(s_doc[sk]["code_continuation"]["eff_agent_448_tps"], q_doc[qk]["kl_mean"]) for qk, sk, _ in unif_pts]
    parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in u_coords)}" fill="none" stroke="#9ca3af" stroke-width="2" stroke-dasharray="6,4"/>')

    # LuckyRoute Head 1+2 Pareto curve
    hr_pts = [
        ("exact", "exact_stock_d1", "Kernels Only (19.2)", -10, -14),
        ("exact", "head2_lossless_d2", "Head 2 Only (27.7, 0 KL)", -8, 18),
        ("taper_cons_red", "taper_cons_red_h2", "Head 1+2 Conservative (50.6, KL=0.064)", -95, 22),
        ("taper_bal_red", "taper_bal_red_h2", "Head 1+2 Balanced (56.3, KL=0.085)", 8, 18),
        ("taper_fast_red", "taper_fast_red_h2", "Head 1+2 Fast (61.8, KL=0.142)", -212, 4),
        ("aggressive", "aggressive_bu_h2", "Head 1+2 Max Speed (63.2)", -195, 4),
    ]
    hr_coords = [xy(s_doc[sk]["code_continuation"]["eff_agent_448_tps"], q_doc[qk]["kl_mean"]) for qk, sk, _, _, _ in hr_pts]
    parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in hr_coords)}" fill="none" stroke="#059669" stroke-width="3"/>')

    for (qk, sk, lbl), (x, y) in zip(unif_pts[1:], u_coords[1:]):
        parts.append(f'<rect x="{x-4.5:.1f}" y="{y-4.5:.1f}" width="9" height="9" fill="#6b7280"/>')
        parts.append(f'<text x="{x-12:.1f}" y="{y-10:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{lbl}</text>')

    for (qk, sk, lbl, dx, dy), (x, y) in zip(hr_pts, hr_coords):
        fill = "#111827" if sk == "exact_stock_d1" else ("#2563eb" if sk == "head2_lossless_d2" else "#059669")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{fill}" stroke="#ffffff" stroke-width="1.8"/>')
        parts.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" font-size="11" font-weight="600" fill="{fill}">{lbl}</text>')

    out = FIGURES_DIR / "fig2_pareto_frontier.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_standard_20task_and_15k() -> Optional[Path]:
    """Fig 3: 20-Task Standard Accuracy + 18.4k-Context Agent Speed & SSD Reduction."""
    rep_path = ARTIFACTS_DIR / "standard_20task_15k_report.json"
    if not rep_path.exists():
        return None
    rep = json.loads(rep_path.read_text())["results"]
    modes = [
        ("off", "Kernels Only", "#6b7280"),
        ("taper_bal_red", "Head 1+2 Bal.", "#2563eb"),
        ("taper_fast_red", "Head 1+2 Fast", "#059669"),
        ("taper_fast_bu_rp", "Head 1+2 BU", "#7c3aed"),
    ]
    modes = [m for m in modes if m[0] in rep]
    if not modes:
        return None

    W, H = 960, 400
    parts = [
        '<text x="480" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        'Production oMLX + Real DSpark MTP: 20-Task Executable Suite &amp; 18.4k-Context Agent</text>'
    ]

    # Panel A: Mean 20-task tok/s & long-context tok/s grouped bars
    ax, ay, aw, ah = 65, 65, 410, 270
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{ax+aw/2}" y="{ay-10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Live Decode Speed (tok/s, Real DSpark MTP)</text>')
    max_tps = max(max(rep[k]["mean_server_tps"], rep[k]["long_context_15k"].get("server_tps") or 0) for k, _, _ in modes) * 1.2
    step_w = aw / len(modes)
    for i, (k, lbl, col) in enumerate(modes):
        r = rep[k]
        t20 = r["mean_server_tps"]
        t15 = r["long_context_15k"].get("server_tps") or 0.0
        cx = ax + (i + 0.5) * step_w
        h1 = (t20 / max_tps) * (ah - 30)
        h2 = (t15 / max_tps) * (ah - 30)
        parts.append(f'<rect x="{cx-30:.1f}" y="{ay+ah-h1:.1f}" width="26" height="{h1:.1f}" fill="{col}" rx="3"/>')
        parts.append(f'<text x="{cx-17:.1f}" y="{ay+ah-h1-5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{col}">{t20:.1f}</text>')
        parts.append(f'<rect x="{cx+2:.1f}" y="{ay+ah-h2:.1f}" width="26" height="{h2:.1f}" fill="{col}" fill-opacity="0.45" stroke="{col}" stroke-width="1.2" rx="3"/>')
        parts.append(f'<text x="{cx+15:.1f}" y="{ay+ah-h2-5:.1f}" text-anchor="middle" font-size="10" fill="#374151">{t15:.1f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ay+ah+18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1f2937">{lbl}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ay+ah+33}" text-anchor="middle" font-size="9.5" fill="#4b5563">Pass {r["pass_total"]}</text>')
    parts.append(f'<text x="{ax+12}" y="{ay+18}" font-size="10" fill="#374151">Solid = 20-Task Mean | Light = 18.4k-Ctx Agent</text>')

    # Panel B: Total SSD GB read across 20 tasks
    bx, by, bw, bh = 525, 65, 395, 270
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{bx+bw/2}" y="{by-10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) Total NVMe SSD Read Across 20 Tasks (GB, lower = better)</text>')
    max_gb = max(rep[k]["total_ssd_gb_20tasks"] for k, _, _ in modes) * 1.18
    step_b = bw / len(modes)
    for i, (k, lbl, col) in enumerate(modes):
        r = rep[k]
        gb = r["total_ssd_gb_20tasks"]
        cx = bx + (i + 0.5) * step_b
        hb = (gb / max(max_gb, 1.0)) * (bh - 30)
        parts.append(f'<rect x="{cx-22:.1f}" y="{by+bh-hb:.1f}" width="44" height="{hb:.1f}" fill="{col}" rx="4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by+bh-hb-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">{gb:.0f} GB</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by+bh+18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1f2937">{lbl}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by+bh+33}" text-anchor="middle" font-size="9.5" fill="#4b5563">Hit {r["mean_moe_hit_pct"]:.1f}% | {r["mean_gpu_w"]}W</text>')

    out = FIGURES_DIR / "fig3_standard_20task_15k.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_cross_arch_universality() -> Optional[Path]:
    """Fig 4: Cross-Architecture Universality of the Depth-Sensitivity Law & Head 1 Pareto."""
    prof_path = ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
    if not prof_path.exists():
        return None
    ds_prof = json.loads(prof_path.read_text())

    series: List[Tuple[str, str, List[Tuple[float, float]], float, Dict[str, Any]]] = []
    # 1. DeepSeek-V4.1-Flash-1214 (40L, 384E, sqrtsoftplus, MLA+CSA2)
    ds_sens = ds_prof["layer_sensitivity"]
    ds_max = max(r["measured_kl_d035"] for r in ds_sens)
    ds_pts = [(r["layer"] / 39.0, max(r["measured_kl_d035"] / ds_max, 0.003)) for r in ds_sens]
    ds_ratio = ds_max / min(r["measured_kl_d035"] for r in ds_sens)
    ds_pareto = {}
    if (ARTIFACTS_DIR / "pareto_report.json").exists():
        pq = json.loads((ARTIFACTS_DIR / "pareto_report.json").read_text())["quality"]
        ds_pareto = {"miss_red": pq["taper_bal_red"]["miss_cut_pct"], "kl": pq["taper_bal_red"]["kl_mean"], "top5": pq["taper_bal_red"]["top5_agree"] * 100.0}
    series.append((f"DeepSeek-V4.1 (384E, {ds_ratio:.0f}×)", "#dc2626", ds_pts, ds_ratio, ds_pareto))

    # 2..N: Load every available generalization JSON (prefer external-1024 runs when available)
    gen_specs = [
        ("gen_Qwen4-35B-A3B-oQ4e-mtp_ext1024.json", "Qwen4-35B-A3B (256E, ext1024)", "#2563eb"),
        ("gen_Qwen4-35B-A3B-oQ4e-mtp.json", "Qwen4-35B-A3B (256E, r=0.48)", "#2563eb"),
        ("gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_ext1024_r072.json", "NemoChonk-Nano oQ4e (512E, ext1024 r=0.72)", "#059669"),
        ("gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r072.json", "NemoChonk-Nano oQ4e (512E, r=0.72)", "#059669"),
        ("gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json", "Mistral-5-Nano (512E, r=0.72)", "#059669"),
        ("gen_Jundot-GLM-5.3-Flash-oQ4e-mtp_ext1024.json", "GLM-5.3-Flash (288E, ext1024)", "#7c3aed"),
        ("gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json", "GLM-5.3-Flash (288E, r=0.48)", "#7c3aed"),
    ]
    seen_families = set()
    for fname, base_lbl, col in gen_specs:
        fpath = GEN_DIR / fname
        if not fpath.exists():
            continue
        fam_tag = "qwen4" if "Qwen4" in fname else ("nano" if "Nano" in fname else ("glm53" if "GLM" in fname else fname))
        if fam_tag in seen_families:
            continue
        seen_families.add(fam_tag)
        g = json.loads(fpath.read_text())
        ls = g["depth_sensitivity"]["layers"]
        mx_kl = max(max(r["kl"] for r in ls), 1e-6)
        n_l = max(len(ls) - 1, 1)
        pts = [(r["layer"] / n_l, max(r["kl"] / mx_kl, 0.003)) for r in ls]
        ratio = float(g["depth_sensitivity"]["max_min_ratio"])
        p_key = "taper_fast_red" if "taper_fast_red" in g["pareto"] and g["pareto"]["taper_fast_red"]["kl"] < 0.02 else "taper_bal_red"
        pr = g["pareto"].get(p_key, {})
        series.append((
            f"{base_lbl.split('(')[0].strip()} ({g['meta']['n_experts']}E, {ratio:.0f}×)",
            col,
            pts,
            ratio,
            {"miss_red": pr.get("miss_reduction_pct", 0.0), "kl": pr.get("kl", 0.0), "top5": pr.get("top5", 0.0) * 100.0},
        ))

    if len(series) < 2:
        return None

    W, H = 980, 420
    parts: List[str] = [
        '<text x="490" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        'LuckyRoute Cross-Architecture Universality: Exponential Depth-Sensitivity Decay Across 2026 Frontier MoE Families</text>'
    ]

    # Panel A: Normalized Depth vs Log Relative KL Sensitivity
    lx, ly, lw, lh = 72, 60, 460, 290
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Normalized Layer Sensitivity KL(L) / max KL (log scale)</text>')

    log_min, log_max = math.log10(0.003), math.log10(1.25)
    for val in [0.005, 0.01, 0.03, 0.1, 0.3, 1.0]:
        yy = ly + lh - (math.log10(val) - log_min) / (log_max - log_min) * lh
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{val:g}</text>')
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = lx + 14 + frac * (lw - 28)
        parts.append(f'<text x="{xx:.1f}" y="{ly + lh + 16}" text-anchor="middle" font-size="10" fill="#4b5563">{int(frac*100)}%</text>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly + lh + 34}" text-anchor="middle" font-size="11" fill="#374151">Normalized MoE Depth (0% = First MoE Layer, 100% = Final MoE Layer)</text>')

    for lbl, col, pts, _, _ in series:
        poly = " ".join(
            f"{lx + 14 + d * (lw - 28):.1f},{ly + lh - (math.log10(v) - log_min) / (log_max - log_min) * lh:.1f}"
            for d, v in pts
        )
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.2" stroke-opacity="0.92"/>')

    # Legend box in Panel A (bottom-left)
    leg_h = 18 * len(series) + 12
    parts.append(f'<rect x="{lx + 12}" y="{ly + lh - leg_h - 10}" width="250" height="{leg_h}" fill="#ffffff" fill-opacity="0.92" stroke="#e5e7eb" rx="4"/>')
    for idx, (lbl, col, _, _, _) in enumerate(series):
        yy = ly + lh - leg_h + 6 + idx * 18
        parts.append(f'<line x1="{lx + 20}" y1="{yy}" x2="{lx + 40}" y2="{yy}" stroke="{col}" stroke-width="2.5"/>')
        parts.append(f'<text x="{lx + 46}" y="{yy + 4}" font-size="10.5" font-weight="600" fill="{col}">{lbl}</text>')

    # Panel B: Head 1 Cold-Miss Reduction (%) & Top-5 Agreement (%) per Architecture
    rx, ry, rw, rh = 575, 60, 370, 290
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) Head 1 Cold-Miss Reduction &amp; Fidelity (Zero Weight Edit)</text>')
    for pct in [20, 40, 60, 80]:
        yy = ry + rh - (pct / 85.0) * (rh - 24)
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{pct}%</text>')

    step = rw / len(series)
    short_map = {
        "DeepSeek-V4.1": "DS-V4.1",
        "Qwen4-35B-A3B": "Qwen4-35B",
        "NemoChonk-Nano oQ4e": "Nano-95B",
        "NemoChonk-Nano": "Nano-95B",
        "Mistral-5-Nano": "Nano-95B",
        "GLM-5.3-Flash": "GLM-5.3",
    }
    for i, (lbl, col, _, _, pinfo) in enumerate(series):
        raw_name = lbl.split("(")[0].strip()
        short_name = short_map.get(raw_name, raw_name[:9])
        if "r=0.48" in lbl:
            short_name += " r48"
        elif "r=0.72" in lbl:
            short_name += " r72"
        mr = float(pinfo.get("miss_red", 0.0))
        kl = float(pinfo.get("kl", 0.0))
        t5 = float(pinfo.get("top5", 0.0))
        cx = rx + (i + 0.5) * step
        bh = (mr / 85.0) * (rh - 24)
        bw = min(46, step - 16)
        parts.append(f'<rect x="{cx - bw/2:.1f}" y="{ry + rh - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh - bh - 7:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">-{mr:.1f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1f2937">{short_name}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh + 28}" text-anchor="middle" font-size="8.5" fill="#4b5563">KL {kl:.3f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh + 39}" text-anchor="middle" font-size="8.5" fill="#4b5563">T5 {t5:.1f}%</text>')

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "fig4_cross_arch_universality.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_joint_breakthrough() -> Optional[Path]:
    """Fig 5: LuckyRoute 3-Head Joint Co-Design (Head 1+2 vs Base vs Turbo, Zero Steering)."""
    rep_path = BENCH_RESULTS_DIR / "joint_breakthrough_report.json"
    if not rep_path.exists():
        return None
    rep = json.loads(rep_path.read_text())["results"]
    cfgs = [
        ("E8_champ_ref", "Head 1+2 (Batch-Union)", "Head 1+2 (BU)", "#6b7280"),
        ("E10_joint_fast_v2", "LuckyRoute (Base)", "LuckyRoute Base", "#2563eb"),
        ("E11_joint_turbo_v2", "LuckyRoute (Turbo)", "LuckyRoute Turbo", "#059669"),
    ]
    cfgs = [c for c in cfgs if c[0] in rep]
    if len(cfgs) < 2:
        return None

    W, H = 980, 410
    parts: List[str] = [
        '<text x="490" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        'LuckyRoute 3-Head Joint Co-Design (Head 0 Capacity + Head 1 + Head 2): Zero Extra RAM, -79% SSD I/O</text>'
    ]

    # Panel A: Real Live Decode Speed across 3 tiers (Coding Warm, 18k Agent, 52.4k Review)
    ax, ay, aw, ah = 68, 64, 460, 272
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{ax + aw/2}" y="{ay - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Pristine Live Decode Speed (tok/s, Zero Steering)</text>')
    max_tps = 70.0
    for t in [20, 40, 60]:
        yy = ay + ah - (t / max_tps) * (ah - 24)
        parts.append(f'<line x1="{ax}" y1="{yy:.1f}" x2="{ax+aw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{ax - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{t}</text>')

    tiers = [
        ("Coding Warm", lambda r: r["runs"]["coding_warm"]["server_tps"]),
        ("18k Agent Code", lambda r: r["runs"]["ctx18k_code"]["server_tps"]),
        ("52.4k Arch Review", lambda r: r["runs"]["ctx55k_review"]["server_tps"]),
    ]
    grp_w = aw / len(tiers)
    bar_w = 34
    for gi, (tlabel, fn) in enumerate(tiers):
        gx = ax + (gi + 0.5) * grp_w
        parts.append(f'<text x="{gx:.1f}" y="{ay + ah + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1f2937">{tlabel}</text>')
        for ci, (cid, _, _, col) in enumerate(cfgs):
            val = float(fn(rep[cid]))
            bx = gx + (ci - (len(cfgs) - 1) / 2.0) * (bar_w + 5) - bar_w / 2.0
            bh = (val / max_tps) * (ah - 24)
            parts.append(f'<rect x="{bx:.1f}" y="{ay + ah - bh:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            parts.append(f'<text x="{bx + bar_w/2:.1f}" y="{ay + ah - bh - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">{val:.1f}</text>')

    # Legend inside Panel A
    parts.append(f'<rect x="{ax + 12}" y="{ay + 10}" width="185" height="58" fill="#ffffff" fill-opacity="0.92" stroke="#e5e7eb" rx="4"/>')
    for ci, (_, lbl, _, col) in enumerate(cfgs):
        yy = ay + 24 + ci * 17
        parts.append(f'<rect x="{ax + 20}" y="{yy - 8}" width="12" height="10" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{ax + 38}" y="{yy + 1}" font-size="9.5" font-weight="600" fill="#374151">{lbl}</text>')

    # Panel B: 10-Request Total NVMe SSD Reads (GB) & Miss Count
    bx, by, bw, bh = 575, 64, 370, 272
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{bx + bw/2}" y="{by - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) 10-Request Total NVMe SSD Reads (GB, lower = better)</text>')
    max_gb = max(rep[c[0]]["summary"]["total_ssd_gb"] for c in cfgs) * 1.18
    step_b = bw / len(cfgs)
    for ci, (cid, _, short_lbl, col) in enumerate(cfgs):
        s = rep[cid]["summary"]
        gb = float(s["total_ssd_gb"])
        ms = int(s["total_misses"])
        cx = bx + (ci + 0.5) * step_b
        hbar = (gb / max_gb) * (bh - 28)
        parts.append(f'<rect x="{cx - 28:.1f}" y="{by + bh - hbar:.1f}" width="56" height="{hbar:.1f}" fill="{col}" rx="4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by + bh - hbar - 7:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{col}">{gb:.1f} GB</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by + bh + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1f2937">{short_lbl}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by + bh + 33}" text-anchor="middle" font-size="9.5" fill="#4b5563">{ms:,} misses | {s["guards_passed"]} guards</text>')

    out = FIGURES_DIR / "fig5_joint_breakthrough_io.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_kl_convexity_and_qwen4_head2() -> Optional[Path]:
    """Fig 6: Empirical Power-Law KL Convexity (R^2=0.9989) & Qwen4 External-1024 Head 2 DLR Phase Transition."""
    p_path = ARTIFACTS_DIR / "pareto_report.json"
    q_path = GEN_DIR / "gen_Qwen4-35B-A3B-oQ4e-mtp_ext1024.json"
    if not (p_path.exists() and q_path.exists()):
        return None
    pq = json.loads(p_path.read_text())["quality"]
    qd = json.loads(q_path.read_text())

    base_mr = float(pq["exact"]["cold_miss_rate"])
    pts = [(0.0, 0.0, "Exact")]
    for k, lbl in [("uniform_d020", "δ=0.20"), ("uniform_d040", "δ=0.40"), ("uniform_d070", "δ=0.70")]:
        pts.append((base_mr - float(pq[k]["cold_miss_rate"]), float(pq[k]["kl_mean"]), lbl))

    W, H = 980, 400
    parts: List[str] = [
        '<text x="490" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        'LuckyRoute Theoretical Foundations: Super-Quadratic KL Convexity (R²=0.9989) &amp; External-1024 Head 2 Phase Transition</text>'
    ]

    # Panel A: Empirical KL(sub) = 3.093 * sub^2.361
    lx, ly, lw, lh = 72, 62, 420, 272
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Measured Full-Vocab KL vs. Substituted Route Fraction</text>')
    x_max, y_max = 0.40, 0.32
    for v in [0.1, 0.2, 0.3, 0.4]:
        xx = lx + (v / x_max) * lw
        parts.append(f'<line x1="{xx:.1f}" y1="{ly}" x2="{xx:.1f}" y2="{ly+lh}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{xx:.1f}" y="{ly+lh+16}" text-anchor="middle" font-size="10" fill="#6b7280">{v:.1f}</text>')
    for v in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        yy = ly + lh - (v / y_max) * lh
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{v:.2f}</text>')

    curve = []
    for i in range(41):
        s = (i / 40.0) * 0.38
        kl = 3.093 * (s ** 2.361)
        curve.append(f"{lx + (s / x_max) * lw:.1f},{ly + lh - min(kl / y_max, 1.0) * lh:.1f}")
    parts.append(f'<polyline points="{" ".join(curve)}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')
    for s, kl, lbl in pts:
        xx = lx + (s / x_max) * lw
        yy = ly + lh - (kl / y_max) * lh
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy = (10, -8) if s < 0.3 else (-12, -12)
        parts.append(f'<text x="{xx+dx:.1f}" y="{yy+dy:.1f}" font-size="10" font-weight="600" fill="#991b1b">{lbl} ({kl:.3f})</text>')
    parts.append(f'<rect x="{lx+14}" y="{ly+12}" width="232" height="36" fill="#ffffff" fill-opacity="0.92" stroke="#e5e7eb" rx="4"/>')
    parts.append(f'<text x="{lx+22}" y="{ly+28}" font-size="10.5" font-weight="700" fill="#1d4ed8">Fit: KL(s) = 3.093 · s^2.361</text>')
    parts.append(f'<text x="{lx+22}" y="{ly+42}" font-size="10" fill="#374151">R² = 0.99890 (super-quadratic convex)</text>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly + lh + 34}" text-anchor="middle" font-size="11" fill="#374151">Substituted Cold-Route Fraction (s)</text>')

    # Panel B: Qwen4-35B External-1024 Head 2 DirectLogitRes F1 vs Zero-Shot
    rx, ry, rw, rh = 550, 62, 395, 272
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) Qwen4-35B External-1024: Head 2 DLR vs Zero-Shot F1</text>')
    rows = qd.get("head2_dlr_m1", [])
    max_f1 = 55.0
    for pct in [10, 20, 30, 40, 50]:
        yy = ry + rh - (pct / max_f1) * (rh - 22)
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{pct}%</text>')

    step = rw / max(len(rows), 1)
    for i, r in enumerate(rows):
        cx = rx + (i + 0.5) * step
        zf = r["zs_f1"] * 100.0
        df = r["dlr_f1"] * 100.0
        hz = (zf / max_f1) * (rh - 22)
        hd = (df / max_f1) * (rh - 22)
        parts.append(f'<rect x="{cx-21:.1f}" y="{ry+rh-hz:.1f}" width="19" height="{hz:.1f}" fill="#9ca3af" rx="2"/>')
        parts.append(f'<rect x="{cx+2:.1f}" y="{ry+rh-hd:.1f}" width="19" height="{hd:.1f}" fill="#059669" rx="2"/>')
        gain = (df - zf)
        g_lbl = f"+{gain:.1f}" if gain > 0.05 else "0.0"
        parts.append(f'<text x="{cx+11:.1f}" y="{ry+rh-hd-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#047857">{g_lbl}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh+16}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1f2937">L{r["src"]:02d}→{r["dst"]:02d}</text>')
    parts.append(f'<text x="{rx+12}" y="{ry+18}" font-size="10" fill="#374151">Gray = Zero-Shot | Green = Head 2 DLR (5/6 layers +4.6% to +16.3%)</text>')

    out = FIGURES_DIR / "fig6_kl_convexity_and_head2_qwen4.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def _find_latest_speed_summary(required_key: str) -> Optional[Dict[str, Any]]:
    cands = sorted(BENCH_RESULTS_DIR.glob("speed_summary_*.json"))
    for p in reversed(cands):
        try:
            d = json.loads(p.read_text())
            if required_key in d:
                return d
        except Exception:
            continue
    return None


def plot_orthogonality_2x2() -> Optional[Path]:
    """Fig 7: 2x2 Kernel-vs-Algorithm Orthogonality Matrix, Head-0 Ablation & LuckyRoute Tiers (95% CIs)."""
    data = _find_latest_speed_summary("S0_stock_omlx_off")
    if data is None:
        return None
    order = [
        ("S0_stock_omlx_off", "Stock\nBaseline", "Stock\nBase", "#9ca3af"),
        ("E0_stock", "Kernels\nOnly", "Kernels\nOnly", "#64748b"),
        ("E15_head0_only", "Head 0\nOnly", "Head 0\nOnly", "#d97706"),
        ("S0_stock_omlx_lucky", "LuckyRoute\n(Stock K.)", "LR\nStock", "#0284c7"),
        ("E10_joint_fast_v2", "LuckyRoute\n(Base)", "LR\nBase", "#2563eb"),
        ("E14_lucky_speed", "LuckyRoute\n(Speed)", "LR\nSpeed", "#7c3aed"),
        ("E13_lucky_pareto", "LuckyRoute\n(Balanced)", "LR\nBal.", "#059669"),
    ]
    rows = [(k, lbl, slbl, col, data[k]) for k, lbl, slbl, col in order if k in data]
    if len(rows) < 4:
        return None

    W, H = 980, 415
    parts: List[str] = []
    parts.append(
        '<text x="490" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        '2×2 Kernel–Algorithm Orthogonality, Head 0 Co-Design Necessity &amp; LuckyRoute Tiers (SpeedBench, n=3)</text>'
    )

    # Panel A: Coding Warm & 50k Cached Throughput with 95% CI error bars
    lx, ly, lw, lh = 58, 62, 500, 268
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Decode Throughput (tok/s, 95% CI): Coding Warm vs 50k Cached</text>')
    max_tps = 75.0
    for tv in [15, 30, 45, 60, 75]:
        yy = ly + lh - (tv / max_tps) * (lh - 20)
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{tv}</text>')

    step = lw / len(rows)
    for i, (k, lbl, _, col, rep) in enumerate(rows):
        cx = lx + (i + 0.5) * step
        cw_s = rep["tiers"]["coding_warm_stats"]
        cw = float(cw_s["mean"])
        cw_lo, cw_hi = cw_s["ci95"]
        c50 = rep["tiers"].get("ctx_50k_cached") or {}
        t50 = float(c50.get("server_tps") or 0.0)
        t50_ci = (c50.get("tps_stats") or {}).get("ci95") or [t50, t50]
        hcw = (cw / max_tps) * (lh - 20)
        h50 = (t50 / max_tps) * (lh - 20)
        parts.append(f'<rect x="{cx-21:.1f}" y="{ly+lh-hcw:.1f}" width="19" height="{hcw:.1f}" fill="{col}" rx="2"/>')
        parts.append(f'<rect x="{cx+2:.1f}" y="{ly+lh-h50:.1f}" width="19" height="{h50:.1f}" fill="{col}" fill-opacity="0.52" stroke="{col}" stroke-width="1" rx="2"/>')
        # Error bars + clean labels above upper CI caps
        yhi_cw = ly + lh - (min(max_tps, cw_hi) / max_tps) * (lh - 20)
        yhi_50 = ly + lh - (min(max_tps, t50_ci[1]) / max_tps) * (lh - 20)
        for x_b, lo, hi in [(cx - 11.5, cw_lo, cw_hi), (cx + 11.5, t50_ci[0], t50_ci[1])]:
            ylo = ly + lh - (max(0.0, lo) / max_tps) * (lh - 20)
            yhi = ly + lh - (min(max_tps, hi) / max_tps) * (lh - 20)
            parts.append(f'<line x1="{x_b:.1f}" y1="{yhi:.1f}" x2="{x_b:.1f}" y2="{ylo:.1f}" stroke="#111827" stroke-width="1.2"/>')
            parts.append(f'<line x1="{x_b-3:.1f}" y1="{yhi:.1f}" x2="{x_b+3:.1f}" y2="{yhi:.1f}" stroke="#111827" stroke-width="1.2"/>')
            parts.append(f'<line x1="{x_b-3:.1f}" y1="{ylo:.1f}" x2="{x_b+3:.1f}" y2="{ylo:.1f}" stroke="#111827" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx-11.5:.1f}" y="{min(yhi_cw, ly+lh-hcw)-5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#111827">{cw:.1f}</text>')
        parts.append(f'<text x="{cx+11.5:.1f}" y="{min(yhi_50, ly+lh-h50)-5:.1f}" text-anchor="middle" font-size="8.5" fill="#374151">{t50:.1f}</text>')
        l0, l1 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+14}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#1f2937">{l0}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+26}" text-anchor="middle" font-size="8.5" fill="#4b5563">{l1}</text>')
    parts.append(f'<text x="{lx+10}" y="{ly+16}" font-size="9.5" fill="#374151">Solid = Coding Warm | Light = 50k Cached (Kernels alone: 1.03×; LuckyRoute alone: 1.66×; Together: 2.77×)</text>')

    # Panel B: 50k SSD Read Collapse (GiB) & GPU Power Roof-Line Shift (W)
    rx, ry, rw, rh = 610, 62, 340, 268
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) 50k SSD Reads (GiB) &amp; GPU Power (W)</text>')
    max_gb = 75.0
    for gv in [15, 30, 45, 60, 75]:
        yy = ry + rh - (gv / max_gb) * (rh - 20)
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{gv}</text>')

    rstep = rw / len(rows)
    gpu_pts: List[str] = []
    for i, (k, _, slbl, col, rep) in enumerate(rows):
        cx = rx + (i + 0.5) * rstep
        gb = float((rep["tiers"].get("ctx_50k_cached") or {}).get("ssd_mb") or 0.0) / 1024.0
        gw = float(rep["summary"].get("mean_gpu_w") or 0.0)
        hgb = (gb / max_gb) * (rh - 20)
        parts.append(f'<rect x="{cx-14:.1f}" y="{ry+rh-hgb:.1f}" width="28" height="{hgb:.1f}" fill="#ef4444" fill-opacity="0.72" rx="2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh-hgb-4:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#991b1b">{gb:.1f}G</text>')
        gy = ry + rh - (gw / max_gb) * (rh - 20)
        gpu_pts.append(f"{cx:.1f},{gy:.1f}")
        s0, s1 = slbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh+14}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#1f2937">{s0}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh+26}" text-anchor="middle" font-size="8" fill="#4b5563">{s1}</text>')
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="{" ".join(gpu_pts)}"/>')
    for i, (_, _, _, _, rep) in enumerate(rows):
        cx = rx + (i + 0.5) * rstep
        gw = float(rep["summary"].get("mean_gpu_w") or 0.0)
        gy = ry + rh - (gw / max_gb) * (rh - 20)
        parts.append(f'<circle cx="{cx:.1f}" cy="{gy:.1f}" r="4.5" fill="#1d4ed8" stroke="#ffffff" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{gy-8:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e40af">{gw:.0f}W</text>')
    parts.append(f'<text x="{rx+10}" y="{ry+16}" font-size="9.5" fill="#374151">Red bars = 50k SSD GiB (-35×) | Blue line = Mean GPU W (15→51W)</text>')

    out = FIGURES_DIR / "fig7_orthogonality_2x2.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def plot_multimodel_live_ab() -> Optional[Path]:
    """Fig 8: Controlled Same-Hardware Mac Studio Live Multi-Model A/B across 4 Frontier 2026 MoE Families."""
    mm = _find_latest_speed_summary("M1_glm53_speed")
    ds = _find_latest_speed_summary("S0_stock_omlx_off")
    if mm is None or ds is None:
        return None

    # Exact controlled pairs (all measured on M2 Ultra 192 GB, unified oMLX backend, zero steering)
    families = [
        ("DeepSeek-V4.1\n(r=0.50, 21MB)", ds["E0_stock"], ds["E13_lucky_pareto"], 21.2, "#059669"),
        ("GLM-5.3 Bal.\n(r=0.48, 14MB)", mm["M1_glm53_off"], mm["M1_glm53_lucky"], 14.1, "#2563eb"),
        ("GLM-5.3 Speed\n(r=0.48, 14MB)", mm["M1_glm53_off"], mm["M1_glm53_speed"], 14.1, "#1d4ed8"),
        ("Nano-95B\n(r=0.48, 3.3MB)", mm["M3_nano_r48_off"], mm["M3_nano_r48_lucky"], 3.34, "#7c3aed"),
        ("Nano-95B\n(r=0.72, 64GB)", mm["M3_nano_r72_off"], mm["M3_nano_r72_lucky"], 3.34, "#a855f7"),
        ("Qwen4-35B\n(r=0.48, 1.8MB)", mm["M2_qwen4_off"], mm["M2_qwen4_lucky"], 1.77, "#d97706"),
    ]

    W, H = 1000, 415
    parts: List[str] = [
        '<text x="500" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">'
        'Controlled Same-Hardware Live oMLX A/B Across 4 Frontier 2026 MoE Families (M2 Ultra, Zero Steering)</text>'
    ]

    # Panel A: Coding Warm Throughput (Exact Baseline vs LuckyRoute)
    lx, ly, lw, lh = 58, 62, 515, 270
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{lx + lw/2}" y="{ly - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(a) Coding Warm Throughput: Exact Baseline vs LuckyRoute (tok/s)</text>')
    max_tps = 72.0
    for tv in [15, 30, 45, 60, 72]:
        yy = ly + lh - (tv / max_tps) * (lh - 22)
        parts.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{lx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{tv}</text>')

    step = lw / len(families)
    for i, (lbl, off_r, on_r, slab_mb, col) in enumerate(families):
        cx = lx + (i + 0.5) * step
        t_off = float(off_r["tiers"]["coding_warm_stats"]["mean"])
        t_on = float(on_r["tiers"]["coding_warm_stats"]["mean"])
        sp = t_on / max(t_off, 1e-6)
        ho = (t_off / max_tps) * (lh - 22)
        hn = (t_on / max_tps) * (lh - 22)
        parts.append(f'<rect x="{cx-24:.1f}" y="{ly+lh-ho:.1f}" width="21" height="{ho:.1f}" fill="#9ca3af" rx="2"/>')
        parts.append(f'<rect x="{cx+2:.1f}" y="{ly+lh-hn:.1f}" width="21" height="{hn:.1f}" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{cx-13.5:.1f}" y="{ly+lh-ho-4:.1f}" text-anchor="middle" font-size="8.5" fill="#4b5563">{t_off:.1f}</text>')
        parts.append(f'<text x="{cx+12.5:.1f}" y="{ly+lh-hn-4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="{col}">{t_on:.1f}</text>')
        parts.append(f'<text x="{cx+12.5:.1f}" y="{ly+lh-hn-15:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#111827">{sp:.2f}×</text>')
        l0, l1 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+15}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#1f2937">{l0}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ly+lh+27}" text-anchor="middle" font-size="8" fill="#4b5563">{l1}</text>')
    parts.append(f'<text x="{lx+10}" y="{ly+16}" font-size="9.5" fill="#374151">Gray = Exact Baseline | Color = LuckyRoute (4/4 architectures faster on identical M2 Ultra)</text>')

    # Panel B: Live SSD Read Reduction Factor (×) & Hit Rate Lift
    rx, ry, rw, rh = 622, 62, 348, 270
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f9fafb" stroke="#e5e7eb" rx="6"/>')
    parts.append(f'<text x="{rx + rw/2}" y="{ry - 10}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">(b) Live Warm SSD Read Cut (×) &amp; Hit Rate (%)</text>')
    # Log-scale bars for SSD cut (1x..20x)
    max_log = math.log10(25.0)
    for mult in [1, 2, 5, 10, 20]:
        yy = ry + rh - (math.log10(mult) / max_log) * (rh - 26)
        parts.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{mult}×</text>')

    rstep = rw / len(families)
    for i, (lbl, off_r, on_r, _, col) in enumerate(families):
        cx = rx + (i + 0.5) * rstep
        ssd_off = 0.5 * (float(off_r["tiers"]["coding_warm_1"]["ssd_mb"]) + float(off_r["tiers"]["coding_warm_2"]["ssd_mb"]))
        ssd_on = 0.5 * (float(on_r["tiers"]["coding_warm_1"]["ssd_mb"]) + float(on_r["tiers"]["coding_warm_2"]["ssd_mb"]))
        cut = max(1.0, ssd_off / max(ssd_on, 1.0))
        hit_on = 0.5 * (float(on_r["tiers"]["coding_warm_1"]["moe_hit_pct"]) + float(on_r["tiers"]["coding_warm_2"]["moe_hit_pct"]))
        hb = min(rh - 26, (math.log10(cut) / max_log) * (rh - 26))
        parts.append(f'<rect x="{cx-15:.1f}" y="{ry+rh-hb:.1f}" width="30" height="{hb:.1f}" fill="{col}" fill-opacity="0.82" rx="2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh-hb-5:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#111827">{cut:.1f}×</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh-hb-16:.1f}" text-anchor="middle" font-size="8" fill="#374151">{hit_on:.1f}%</text>')
        l0 = lbl.split("\n")[0].replace("GLM-5.3 ", "GLM-")
        parts.append(f'<text x="{cx:.1f}" y="{ry+rh+15}" text-anchor="middle" font-size="8" font-weight="600" fill="#1f2937">{l0}</text>')
    parts.append(f'<text x="{rx+10}" y="{ry+16}" font-size="9.5" fill="#374151">Log scale: SSD cut 4.0×–15.8× across all 4 families (labels: hit %)</text>')

    out = FIGURES_DIR / "fig8_multimodel_live_ab.svg"
    out.write_text(_svg_wrap(W, H, "\n".join(parts)))
    return out


def main() -> None:
    f1 = plot_depth_sensitivity_and_head2()
    f2 = plot_pareto_frontier()
    f3 = plot_standard_20task_and_15k()
    f4 = plot_cross_arch_universality()
    f5 = plot_joint_breakthrough()
    f6 = plot_kl_convexity_and_qwen4_head2()
    f7 = plot_orthogonality_2x2()
    f8 = plot_multimodel_live_ab()
    generated = [str(f) for f in (f1, f2, f3, f4, f5, f6, f7, f8) if f is not None]
    print("[Plot] Generated:", ", ".join(generated))


if __name__ == "__main__":
    main()
