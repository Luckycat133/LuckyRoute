#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for LuckyRoute vNext sections.

Outputs (in docs/paper/figures/):
  1. fig_tiered_precision_pareto.pdf
     - Panel (a): 192 GB Mac Studio (M2 Ultra) DeepSeek-V4.1 Quality vs. Speed
       Double Pareto frontier (Exact 4-bit, Uniform 2-bit Trellis, 2-Tier
       LuckyRoute, and 3-Tier Mixed-Precision LuckyRoute).
     - Panel (b): 64 GB Mac mini (M5 Pro, NAX) Cross-Regime Throughput &
       automatic KKT Break-Even back-off on saturated caches.
  2. fig_online_burst_multifamily.pdf
     - Panel (a): 5-Family x 4-Regime Unified Speedup & Adaptive Draft Width
       heatmap loaded directly from benchmarks/results/unified_vnext_sim.json.
     - Panel (b): Per-regime geometric-mean progression (Naive Burst d=12
       Cold-Union Explosion vs. Static Calibrated vs. Zero-Shot Online+Clique
       vs. Unified Online+Burst/Tree).

Pure CPU Python/matplotlib; zero GPU/MLX execution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path("/Users/Shared/projects/LuckyRoute")
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
OUT_DIR = REPO_ROOT / "docs" / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE = {
    "black": "#1A1A1A",
    "gray": "#6E7781",
    "light_gray": "#D0D7DE",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}


def _configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "axes.labelweight": "bold",
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.3,
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.65,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def plot_tiered_precision_pareto() -> Path:
    """Create fig_tiered_precision_pareto.pdf (2-panel Double Pareto & M5 Pro)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.16, 1.0]}
    )
    fig.subplots_adjust(left=0.062, right=0.985, top=0.855, bottom=0.145, wspace=0.23)

    # ------------------------------------------------------------------
    # Panel (a): DeepSeek-V4.1 192 GB M2 Ultra Double Pareto Frontier
    # Source: docs/TIERED_PRECISION_LUCKYROUTE.md Sections 5.2 & 5.4
    # ------------------------------------------------------------------
    ax1.set_facecolor("#FAFAFB")
    ax1.grid(True, zorder=0)

    ex_x, ex_y = 8.9, 0.00
    q2_x, q2_y = 19.7, 5.18

    t2_x = np.array([12.8, 15.0, 18.4, 22.3])
    t2_y = np.array([1.10, 2.25, 4.06, 6.17])

    t3_x = np.array([17.5, 22.6, 31.6, 38.2])
    t3_y = np.array([1.10, 2.13, 3.41, 4.46])

    # Shade Double Pareto Dominance region (faster than Uniform 2-bit & lower dPPL)
    dom_rect = FancyBboxPatch(
        (q2_x, 0.0),
        41.8 - q2_x,
        q2_y,
        boxstyle="round,pad=0.0,rounding_size=0.4",
        facecolor=OKABE["green"],
        alpha=0.075,
        edgecolor="none",
        zorder=1,
    )
    ax1.add_patch(dom_rect)
    ax1.axvline(q2_x, color=OKABE["vermillion"], linestyle=":", linewidth=0.95, alpha=0.70, zorder=1)
    ax1.axhline(q2_y, color=OKABE["vermillion"], linestyle=":", linewidth=0.95, alpha=0.70, zorder=1)
    ax1.text(
        41.0, 0.25, "Double Pareto Zone\n(faster & lower ΔPPL\nthan Uniform 2-bit)",
        ha="right", va="bottom", fontsize=7.1, fontweight="bold",
        color="#046C4E", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#A7F3D0", alpha=0.92)
    )

    ax1.plot(
        t2_x, t2_y, linestyle="--", marker="o", markersize=5.8, linewidth=1.9,
        color=OKABE["blue"], label="2-Tier LuckyRoute (4-bit RAM + SSD)", zorder=4
    )
    ax1.plot(
        t3_x, t3_y, linestyle="-", marker="s", markersize=6.2, linewidth=2.4,
        color=OKABE["green"], label="3-Tier Mixed-Precision (Calibrated)", zorder=5
    )
    ax1.scatter(
        [33.0], [3.53], marker="^", s=60, facecolor="#FFFFFF",
        edgecolor=OKABE["green"], linewidth=1.8, zorder=6,
        label="3-Tier Mixed-Precision (Zero-Shot)"
    )
    ax1.scatter(
        [ex_x], [ex_y], marker="D", s=56, color=OKABE["gray"],
        edgecolor="#FFFFFF", linewidth=0.8, zorder=6, label="Exact 4-bit Offload"
    )
    ax1.scatter(
        [q2_x], [q2_y], marker="X", s=76, color=OKABE["vermillion"],
        edgecolor="#FFFFFF", linewidth=0.7, zorder=6, label="Uniform 2-bit Trellis (r=0.80)"
    )

    # Non-overlapping annotations
    ax1.annotate(
        "Exact 4-bit (8.9 tok/s, 0%)",
        xy=(ex_x, ex_y), xytext=(11.5, -0.05),
        fontsize=7.0, color="#374151", va="center",
        arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.85, shrinkA=2, shrinkB=4)
    )
    ax1.annotate(
        "Uniform 2-bit\n(19.7 tok/s, +5.18%)",
        xy=(q2_x, q2_y), xytext=(23.8, 5.42),
        fontsize=7.1, fontweight="bold", color=OKABE["vermillion"],
        arrowprops=dict(arrowstyle="->", color=OKABE["vermillion"], lw=0.95, shrinkA=2, shrinkB=5)
    )
    # Iso-PPL horizontal arrow from 2-Tier Conservative to 3-Tier Conservative
    ax1.annotate(
        "", xy=(17.0, 1.10), xytext=(13.3, 1.10),
        arrowprops=dict(arrowstyle="->", color=OKABE["green"], lw=1.4)
    )
    ax1.text(15.2, 0.72, "+36.7% @ iso-PPL", ha="center", va="top", fontsize=6.9,
             fontweight="bold", color="#046C4E")

    # Default operating point callout (placed cleanly in open space above curve)
    ax1.annotate(
        "Default 3-Tier: 31.6 tok/s (+3.41%)\n1.71× vs 2-Tier | 1.60× vs 2-bit",
        xy=(31.6, 3.41), xytext=(20.2, 4.18),
        fontsize=6.6, fontweight="bold", color="#046C4E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=OKABE["green"], lw=0.85, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=OKABE["green"], lw=1.0, shrinkA=2, shrinkB=5)
    )
    ax1.annotate(
        "High-Speed\n38.2 tok/s (+4.46%)",
        xy=(38.2, 4.46), xytext=(34.5, 5.95),
        fontsize=7.0, color="#046C4E", ha="center",
        arrowprops=dict(arrowstyle="->", color=OKABE["green"], lw=0.95, shrinkA=2, shrinkB=5)
    )

    ax1.set_xlim(7.2, 42.2)
    ax1.set_ylim(-0.45, 8.20)
    ax1.set_xlabel("Throughput (tok/s, higher is better →)")
    ax1.set_ylabel("Est. WikiText-2 ΔPPL vs. FP4 (%, lower is better ↓)")
    ax1.set_title("(a) DeepSeek-V4.1 (192 GB M2 Ultra, 141 GiB Exact RAM)")
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB",
               framealpha=0.94, borderpad=0.28, handlelength=1.7, fontsize=6.6, labelspacing=0.35)

    # ------------------------------------------------------------------
    # Panel (b): 64 GB Mac mini (M5 Pro, NAX) Cross-Regime & KKT Back-Off
    # Source: docs/TIERED_PRECISION_LUCKYROUTE.md Section 5.3
    # ------------------------------------------------------------------
    ax2.set_facecolor("#FAFAFB")
    ax2.grid(True, axis="y", zorder=0)

    regimes = [
        "NemoChonk-Nano-95B\n(30.4 GiB, r=0.65)",
        "Qwen4-35B Tight\n(8.5 GiB, r=0.48)",
        "Qwen4-35B Saturated\n(15.0 GiB, r=0.85)",
    ]
    exact_vals = [30.6, 37.5, 49.4]
    uni2_vals = [28.2, 33.5, 36.0]
    t2_vals = [33.9, 40.4, 49.6]
    t3_vals = [34.7, 40.7, 49.6]

    x = np.arange(len(regimes))
    w = 0.19

    b1 = ax2.bar(x - 1.5 * w, exact_vals, width=w, color=OKABE["gray"],
                 edgecolor="#FFFFFF", linewidth=0.5, label="Exact 4-bit Offload", zorder=3)
    b2 = ax2.bar(x - 0.5 * w, uni2_vals, width=w, color=OKABE["vermillion"],
                 edgecolor="#FFFFFF", linewidth=0.5, label="Uniform 2-bit Trellis", zorder=3)
    b3 = ax2.bar(x + 0.5 * w, t2_vals, width=w, color=OKABE["blue"],  # noqa: F841
                 edgecolor="#FFFFFF", linewidth=0.5, label="2-Tier LuckyRoute", zorder=3)
    b4 = ax2.bar(x + 1.5 * w, t3_vals, width=w, color=OKABE["green"],
                 edgecolor="#FFFFFF", linewidth=0.5, label="3-Tier Mixed-Precision", zorder=3)

    # Value labels on Uniform 2-bit showing speed regression vs Exact 4-bit
    uni_notes = ["−8%", "−11%", "−27%"]
    for bar, note in zip(b2, uni_notes):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0 + 0.02, h + 1.8,
            f"{h:.1f}\n({note})", ha="center", va="bottom",
            fontsize=5.8, fontweight="bold", color=OKABE["vermillion"]
        )

    # Value labels on 3-Tier bars
    t3_notes = ["34.7\n(+23% vs 2b)", "40.7\n(+22% vs 2b)", "49.6\n(0% regr.)"]
    for bar, note in zip(b4, t3_notes):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0 + 0.02, h + 1.8,
            note, ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color="#046C4E"
        )

    # Subtle value labels on Exact bars
    for bar in b1:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0 - 0.02, h + 1.5,
            f"{h:.1f}", ha="center", va="bottom",
            fontsize=6.5, color="#4B5563"
        )

    # KKT automatic back-off callout box cleanly positioned left of 49.4 and below legend
    ax2.annotate(
        "KKT Break-Even Back-Off:\nC₂ → 4.0 slots (0.2% 2-bit)\nAvoids −27% uniform 2-bit tax",
        xy=(x[2] + 1.5 * w, 57.5), xytext=(-0.38, 52.0),
        fontsize=6.7, fontweight="bold", color="#046C4E",
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=OKABE["green"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=OKABE["green"], lw=0.95, shrinkA=2, shrinkB=3,
                        connectionstyle="arc3,rad=-0.12")
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=7.5)
    ax2.set_ylim(0, 73.0)
    ax2.set_ylabel("Throughput (tok/s, higher is better ↑)")
    ax2.set_title("(b) 64 GB Mac mini (M5 Pro): Regimes & KKT Back-Off")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF",
               edgecolor="#D1D5DB", framealpha=0.94, borderpad=0.30, columnspacing=0.85,
               fontsize=7.0)

    fig.suptitle(
        "3-Tier Mixed-Precision Hierarchy (4-bit Hot RAM → 2-bit Warm RAM → 4-bit Cold SSD): Double Pareto & Break-Even Safety",
        fontsize=9.8, fontweight="bold", y=0.965, color="#111827"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig_tiered_precision_pareto.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def _geomean(vals: List[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def plot_online_burst_multifamily() -> Path:
    """Create fig_online_burst_multifamily.pdf from unified_vnext_sim.json."""
    sim_path = RESULTS_DIR / "unified_vnext_sim.json"
    data = json.loads(sim_path.read_text())

    families = [
        ("DeepSeek-V4.1", "DeepSeek-V4.1\n(18.8 MB/E)"),
        ("GLM-5.3-Flash", "GLM-5.3-Flash\n(14.2 MB/E)"),
        ("Mistral-5-Flash", "Mistral-5-Flash\n(10.5 MB/E)"),
        ("Mistral-5-Nano", "NemoChonk-Nano\n(95B, 3.3 MB/E)"),
        ("Qwen4-35B", "Qwen4-35B\n(1.8 MB/E)"),
    ]
    regimes = [
        ("cold_start", "Cold Start"),
        ("topic_switch", "Topic Switch"),
        ("warm_coding", "Warm Coding"),
        ("verbatim_burst", "Verbatim Burst"),
    ]

    # Build speedup matrix (5 x 4) and adaptive draft width matrix (5 x 4)
    sp_mat = np.zeros((len(families), len(regimes)))
    d_mat = np.zeros((len(families), len(regimes)))
    tps_mat = np.zeros((len(families), len(regimes)))

    strat_by_regime: Dict[str, Dict[str, List[float]]] = {
        r_key: {"static": [], "online": [], "unified": []} for r_key, _ in regimes
    }

    for i, (f_key, _) in enumerate(families):
        f_reg = data["cross_model_results"][f_key]["regimes"]
        for j, (r_key, _) in enumerate(regimes):
            s = f_reg[r_key]["strategies"]
            un = s["unified_online_burst_tree"]
            sp_mat[i, j] = un["speedup_vs_exact"]
            d_mat[i, j] = un["mean_draft_nodes_minus_anchor"]
            tps_mat[i, j] = un["throughput_tps"]

            strat_by_regime[r_key]["static"].append(s["static_calibrated_luckyroute"]["speedup_vs_exact"])
            strat_by_regime[r_key]["online"].append(s["zero_shot_online_clique"]["speedup_vs_exact"])
            strat_by_regime[r_key]["unified"].append(un["speedup_vs_exact"])

    # Naive burst d=12 ratios vs Stock MTP from docs/BURST_SPEC_CO_DESIGN.md Section 5
    # Order matches: DeepSeek-V4.1, GLM-5.3-Flash, Mistral-5-Flash, Mistral-5-Nano, Qwen4-35B
    naive_burst_ratios = {
        "cold_start": [0.57, 0.45, 0.46, 0.49, 0.58],
        "topic_switch": [0.49, 0.43, 0.42, 0.47, 0.58],
        "warm_coding": [0.74, 0.63, 0.64, 0.74, 0.83],
        "verbatim_burst": [0.92, 0.88, 0.88, 1.20, 1.20],
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.08, 1.05]}
    )
    fig.subplots_adjust(left=0.145, right=0.985, top=0.845, bottom=0.165, wspace=0.24)

    # ------------------------------------------------------------------
    # Panel (a): 5-Family x 4-Regime Speedup + Adaptive Draft Width Heatmap
    # ------------------------------------------------------------------
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "okabe_teal", ["#F0FDF4", "#A7F3D0", "#34D399", "#059669", "#065F46"]
    )
    im = ax1.imshow(sp_mat, cmap=cmap, aspect="auto", vmin=1.0, vmax=6.5)  # noqa: F841

    for i in range(len(families)):
        for j in range(len(regimes)):
            sp = sp_mat[i, j]
            d_val = d_mat[i, j]
            tps = tps_mat[i, j]
            txt_col = "#FFFFFF" if sp >= 4.0 else "#111827"
            sub_col = "#ECFDF5" if sp >= 4.0 else "#374151"
            ax1.text(
                j, i - 0.14, f"{sp:.2f}×", ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=txt_col
            )
            ax1.text(
                j, i + 0.21, f"{tps:.0f} t/s (d={d_val:.1f})", ha="center", va="center",
                fontsize=6.6, color=sub_col
            )

    # Crisp white cell borders
    ax1.set_xticks(np.arange(len(regimes)))
    ax1.set_xticklabels([r_lbl for _, r_lbl in regimes], fontsize=7.8, fontweight="bold")
    ax1.set_yticks(np.arange(len(families)))
    ax1.set_yticklabels([f_lbl for _, f_lbl in families], fontsize=7.6)
    ax1.set_xticks(np.arange(-0.5, len(regimes), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(families), 1), minor=True)
    ax1.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.8)
    ax1.tick_params(which="minor", bottom=False, left=False)
    ax1.set_title("(a) Unified Stack Speedup vs. Exact (20/20 Non-Regressive)")

    # Bottom summary pill under heatmap
    gm_unified = data["non_regression_audit"]["geomean_unified_speedup_vs_exact"]
    gm_static = data["non_regression_audit"]["geomean_unified_speedup_vs_static"]
    ax1.text(
        0.5, -0.175,
        f"All 20/20 Cells Non-Regressive  |  Geomean: {gm_unified:.2f}× vs. Exact, {gm_static:.2f}× vs. Static Calibrated",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.1,
        fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.8)
    )

    # ------------------------------------------------------------------
    # Panel (b): Cold-Union Explosion vs. Online + Adaptive Burst Progression
    # ------------------------------------------------------------------
    ax2.set_facecolor("#FAFAFB")
    ax2.grid(True, axis="y", zorder=0)

    r_keys = [k for k, _ in regimes]
    r_lbls = [lbl for _, lbl in regimes]

    gm_naive = [_geomean(naive_burst_ratios[k]) for k in r_keys]
    gm_stat = [_geomean(strat_by_regime[k]["static"]) for k in r_keys]
    gm_onl = [_geomean(strat_by_regime[k]["online"]) for k in r_keys]
    gm_uni = [_geomean(strat_by_regime[k]["unified"]) for k in r_keys]

    x = np.arange(len(r_keys))
    w = 0.19

    b_naive = ax2.bar(
        x - 1.5 * w, gm_naive, width=w, color=OKABE["vermillion"],
        edgecolor="#FFFFFF", linewidth=0.5, hatch="///", alpha=0.90,
        label="Naive Burst (d=12, burst trace)", zorder=3
    )
    b_stat = ax2.bar(  # noqa: F841
        x - 0.5 * w, gm_stat, width=w, color=OKABE["orange"],
        edgecolor="#FFFFFF", linewidth=0.5,
        label="Static Calibrated LuckyRoute", zorder=3
    )
    b_onl = ax2.bar(
        x + 0.5 * w, gm_onl, width=w, color=OKABE["blue"],
        edgecolor="#FFFFFF", linewidth=0.5,
        label="Zero-Shot Online + CliqueCache", zorder=3
    )
    b_uni = ax2.bar(
        x + 1.5 * w, gm_uni, width=w, color=OKABE["green"],
        edgecolor="#FFFFFF", linewidth=0.5,
        label="Unified Online + Burst/Tree", zorder=3
    )

    # 1.0x regression threshold line + non-overlapping pill label
    ax2.axhline(1.0, color="#111827", linestyle="--", linewidth=1.0, zorder=4)
    ax2.text(
        1.32, 1.16, "1.0× Exact", ha="center", va="bottom", fontsize=6.6,
        fontweight="bold", color="#374151",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FAFAFB", ec="#D1D5DB", lw=0.5, alpha=0.92),
        zorder=5
    )

    # Bar value labels
    for bar in b_naive:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.06, f"{h:.2f}×",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=OKABE["vermillion"]
        )
    for bar in b_onl:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0 - 0.02, h + 0.06, f"{h:.2f}×",
            ha="center", va="bottom", fontsize=6.2, color=OKABE["blue"]
        )
    for bar in b_uni:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0 + 0.03, h + 0.07, f"{h:.2f}×",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#046C4E"
        )

    # Crisp annotations positioned cleanly in open whitespace
    ax2.annotate(
        "Cold-Union Explosion:\n18/20 regress (to 0.42×)",
        xy=(x[0] - 1.5 * w, gm_naive[0] + 0.28), xytext=(-0.48, 3.15),
        fontsize=6.6, fontweight="bold", color=OKABE["vermillion"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=OKABE["vermillion"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OKABE["vermillion"], lw=0.95, shrinkA=2, shrinkB=3,
                        connectionstyle="arc3,rad=0.18")
    )
    ax2.annotate(
        "SAM + Tree Burst\n(d → 7.1–11.2)",
        xy=(x[3] + 1.5 * w, gm_uni[3] + 0.28), xytext=(1.95, 4.45),
        fontsize=6.8, fontweight="bold", color="#046C4E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=OKABE["green"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OKABE["green"], lw=0.95, shrinkA=2, shrinkB=3)
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(r_lbls, fontsize=7.8, fontweight="bold")
    ax2.set_xlim(-0.55, 3.58)
    ax2.set_ylim(0, 5.35)
    ax2.set_ylabel("5-Family Geomean Speedup vs. Exact Baseline (×)")
    ax2.set_title("(b) Eliminating Cold-Union Explosion Across Regimes")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF",
               edgecolor="#D1D5DB", framealpha=0.94, borderpad=0.30, fontsize=7.0)

    fig.suptitle(
        "Zero-Calibration Online Primal-Dual & Cache-Aware Burst/Tree Speculative Co-Design (Hardware-Calibrated Trace Sim.)",
        fontsize=9.6, fontweight="bold", y=0.965, color="#111827"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig_online_burst_multifamily.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_style()
    p1 = plot_tiered_precision_pareto()
    p2 = plot_online_burst_multifamily()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
