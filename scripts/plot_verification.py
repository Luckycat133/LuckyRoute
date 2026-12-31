#!/usr/bin/env python3
"""Draw the vector figures for verification and the paired quality studies.

Run with Python and Matplotlib. The inputs are aggregate reports.
No model, trace files, network access or GPU are required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "benchmarks" / "results" / "block_placement.json"
OUTPUT = ROOT / "docs" / "paper" / "figures"
WIDTHS = (1, 2, 4, 8, 16)
PAGE = 3.30 * 72  # PDF points
INK = "#192735"
GRAY = "#526373"
RULE = "#B9C5CC"
BLUE = "#00649C"
RUST = "#A73E00"


def canvas(height):
    """Use typographic points, measured from the upper left corner."""
    fig = Figure(figsize=(PAGE / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, PAGE), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, text, *, color=INK, align="left", size=10.1, bold=False):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
            weight="bold" if bold else "normal")


def rule(ax, y, color=RULE):
    ax.plot([2, PAGE - 2], [y, y], color=color, linewidth=0.6, zorder=0)


def write_pdf(fig, output, title):
    # Omit host names and generation times. Keep text as embedded TrueType.
    fig.savefig(output, format="pdf", metadata={
        "Title": title, "Creator": None, "Producer": None,
        "CreationDate": None, "ModDate": None,
    })


def placement_data():
    """Summarize only the original prefill validation split at equal capacity."""
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["geometry"]["topk"] != 6 or report["budget"]["slots"] != 7680:
        raise ValueError("expected the fixed top-6 replay with 7,680 resident slots")
    reductions = {name: [] for name in (
        "uniform_token", "uniform_block", "global_token", "global_block",
    )}
    saved, added = [], []
    for w in WIDTHS:
        plans = report["by_width"][str(w)]["policies"]
        if any(sum(plans[p]["capacities"]) != report["budget"]["slots"] for p in reductions):
            raise ValueError("comparison requires the same total capacity")
        metrics = {p: plans[p]["val_prefill"] for p in reductions}
        base = metrics["uniform_token"]["cold_union"]
        for p, row in metrics.items():
            reductions[p].append(100 * (base - row["cold_union"]) / base)
        token, block = metrics["global_token"], metrics["global_block"]
        saved.append(token["cold_union"] - block["cold_union"])
        added.append(block["cold_assignments"] - token["cold_assignments"])
    if saved[0] or added[0]:
        raise ValueError("width-one block and token rankings must agree")
    return reductions, saved, added


def draw_placement(output):
    reductions, saved, added = placement_data()
    fig, ax = canvas(220)
    label(ax, 2, 10, "(a) Cold-load reduction (%)", size=10.5, bold=True)
    xs = [31, 65, 99, 133, 167]

    def height(percent):
        return 112 - 4.4 * percent

    for tick in range(0, 21, 5):
        y = height(tick)
        ax.plot([25, 173], [y, y], color="#D8E0E6", linewidth=0.6)
        label(ax, 21, y, str(tick), align="right", color=GRAY, size=10.1)
    for x, w in zip(xs, WIDTHS):
        label(ax, x, 126, str(w), align="center", size=10.1)
    label(ax, 99, 141, "Block width", align="center", size=10.1)

    series = [
        ("uniform_token", "Unif. tok", GRAY, "none", "--", 120, False),
        ("uniform_block", "Unif. blk", RUST, "^", "-.", 91, False),
        ("global_token", "Glob. tok", INK, "s", "--", 62, False),
        ("global_block", "Glob. blk", BLUE, "o", "-", 28, True),
    ]
    for name, title, color, marker, style, end, filled in series:
        values = reductions[name]
        ys = [height(v) for v in values]
        ax.plot(xs, ys, color=color, linewidth=1.6 if filled else 1.2,
                linestyle=style, marker=marker, markersize=5 if filled else 5.5,
                markerfacecolor=color if filled else "white", markeredgewidth=1.1)
        ax.plot([xs[-1] + 4, 176], [ys[-1], end], color=color, linewidth=0.8)
        label(ax, 179, end - 5.8, title, color=color, size=10.1)
        label(ax, 179, end + 6.2, f"{values[-1]:.2f}%", color=color, size=10.1, bold=True)

    second = reductions["uniform_block"][1]
    if second < 0:
        ax.plot([xs[1], xs[1]], [105, height(second) - 6], color=RUST, linewidth=0.7)
        label(ax, xs[1], 96, f"{second:.2f}%", align="center", color=RUST, size=10.1)

    label(ax, 2, 159, "(b) Global block vs. global token", size=10.5, bold=True)
    rule(ax, 167)
    rows = [
        (175, "Width", WIDTHS, INK),
        (191, "Fewer U", saved, BLUE),
        (207, "More M", added, RUST),
    ]
    col_xs = [75, 112, 149, 186, 223]
    for y, title, numbers, color in rows:
        label(ax, 3, y, title, color=color, size=10.1, bold=(y == 175))
        for x, value in zip(col_xs, numbers):
            text = str(value)
            label(ax, x, y, text, align="center", color=color, size=10.1, bold=(y == 175))
    rule(ax, 183)
    rule(ax, 218)
    write_pdf(fig, output, "Static placement with fixed top-6 routes in CPU trace replay")


def draw_prefix(output):
    resident, penalty = 1, 1
    raw = (1.5, 3, 1.5)
    first = tuple("a" if a - penalty > resident else "h" for a in raw)

    def rerank(prefix):
        picks = []
        for i, a in enumerate(raw):
            paid = first[:i + 1] if prefix else first
            picks.append("a" if a > resident and "a" in paid else "h")
        return tuple(picks)

    full, causal = rerank(False), rerank(True)
    if (first, full, causal) != (("h", "a", "h"), ("a", "a", "a"), ("h", "a", "a")):
        raise ValueError("the illustrative arrows require a first cold pick at position 2")

    fig, ax = canvas(199)
    label(ax, 2, 10, "Top-1", bold=True, size=10.5)
    label(ax, 52, 10, "Resident h = 1", size=10.1)
    label(ax, PAGE - 2, 10, "Cold penalty = 1", align="right", size=10.1)
    xs = (128, 174, 220)
    rule(ax, 20)
    rows = [
        (31, "Position", (1, 2, 3)),
        (48, "Raw key of a", raw),
        (65, "After penalty", [a - penalty for a in raw]),
        (82, "First pass", first),
    ]
    for y, name, entries in rows:
        bold = y in (31, 82)
        label(ax, 3, y, name, size=10.1, bold=bold)
        for x, value in zip(xs, entries):
            label(ax, x, y, str(value), align="center", size=10.1, bold=bold)
    rule(ax, 40)
    rule(ax, 92)

    for y, name, entries in [(107, "Lookahead", full), (158, "Prefix", causal)]:
        label(ax, 3, y, name, size=10.1, bold=True)
        for i, (x, value) in enumerate(zip(xs, entries)):
            color = INK
            if value != first[i]:
                color, tint = (RUST, "#F7E8DE") if i == 0 else (BLUE, "#DCEBF3")
                ax.add_patch(Rectangle((x - 10, y - 9), 20, 18, facecolor=tint, edgecolor="none"))
            label(ax, x, y, value, align="center", color=color, size=10.1, bold=True)
        for to in ([0, 2] if entries == full else [2]):
            leak = to == 0
            color = RUST if leak else BLUE
            offset = -11 if leak else 11
            arrow_y = y + 15
            ax.add_patch(FancyArrowPatch(
                (xs[1] + offset, arrow_y), (xs[to] - offset, arrow_y),
                arrowstyle="-|>", linestyle="--" if leak else "-", linewidth=1.1,
                color=color, shrinkA=0, shrinkB=0, mutation_scale=8,
            ))
            mid_x = (xs[1] + xs[to]) / 2
            label(ax, mid_x, arrow_y + 11, "Leak" if leak else "Reuse",
                  color=color, align="center", size=10.1)
    rule(ax, 197)
    write_pdf(fig, output, "Full-union leakage and causal prefix reuse in a top-1 example")

def draw_effects(output):
    """Draw a two-column paired forest diagram from WikiText-2 summaries."""

    summary_path = ROOT / "benchmarks" / "results" / "quality_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    specs = (
        ("matched", "uniform_recover", "uniform", "Reuse vs. uniform"),
        ("matched", "uniform_match_recover", "uniform_match", "Reuse vs. mild"),
        ("matched", "mass_guard", "uniform_match_recover", "Parallel vs. mild + reuse"),
        ("reference", "mass_guard", "uniform_match_recover", "Parallel vs. mild + reuse"),
        ("reference", "mass_guard", "max_rank", "Parallel vs. Max Rank"),
        ("reference", "mass_guard", "cache_prior", "Parallel vs. Cache-Prior"),
        ("reference", "paid", "mass_guard", "Sequential vs. parallel"),
        ("reference", "paid_match", "mass_guard", "Tighter vs. parallel"),
    )

    def lookup(study_name, cand, ctrl):
        found = [c for c in payload[study_name]["comparisons"]
                 if (c["candidate"], c["control"]) == (cand, ctrl)]
        if len(found) != 1:
            raise ValueError(f"Expected one comparison of {cand} vs {ctrl} in {study_name}")
        return found[0]

    rows = []
    for study_name, cand, ctrl, row_label in specs:
        rec = lookup(study_name, cand, ctrl)
        ppl_val = float(rec["rel_ppl_pct"])
        ppl_lo, ppl_hi = (float(v) for v in rec["rel_ppl_pct_ci95"])
        c_lo_r, c_hi_r = (float(v) for v in rec["cold_union_ratio_ci95"])
        cold_val = 100.0 * (float(rec["cold_union_ratio"]) - 1.0)
        cold_lo = 100.0 * (c_lo_r - 1.0)
        cold_hi = 100.0 * (c_hi_r - 1.0)
        rows.append((study_name, row_label, ppl_val, ppl_lo, ppl_hi, cold_val, cold_lo, cold_hi))

    width_pt = 7.0 * 72.0
    height_pt = 2.46 * 72.0
    fig = Figure(figsize=(width_pt / 72.0, height_pt / 72.0), facecolor="white")

    pad_top = 24.0
    pad_bottom = 25.0
    label_w = 184.0
    gap_mid = 22.0
    gap_panels = 23.0
    panel_w = (width_pt - label_w - gap_mid - gap_panels - 8.0) / 2.0

    x_ppl_left = label_w + gap_mid
    x_cold_left = x_ppl_left + panel_w + gap_panels

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], xlim=(0.0, width_pt), ylim=(height_pt, 0.0))
    ax_bg.set_axis_off()

    n_rows = len(rows)
    plot_h = height_pt - pad_top - pad_bottom
    row_h = plot_h / n_rows

    boundary = sum(r[0] == "matched" for r in rows)
    ax_bg.add_patch(Rectangle((2, pad_top), width_pt - 4, boundary * row_h,
                              facecolor="#F1F6F9", edgecolor="none"))
    label(ax_bg, 4, pad_top - 9, "Study", size=10.1, bold=True)
    label(ax_bg, 70, pad_top - 9, "Comparison", size=10.1, bold=True)
    label(ax_bg, 4, pad_top + .5 * row_h, "Matched", color=BLUE, size=10.1, bold=True)
    label(ax_bg, 4, pad_top + (boundary + .5) * row_h, "Reference", color=RUST, size=10.1, bold=True)

    def data_range(vals, pad_frac=0.12):
        lo = min(vals)
        hi = max(vals)
        span = max(hi - lo, 1e-6)
        margin = span * pad_frac
        return lo - margin, hi + margin

    from matplotlib.ticker import MaxNLocator

    def nice_ticks(lo, hi):
        ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        return [v for v in ticks if lo <= v <= hi]

    ppl_all = [r[3] for r in rows] + [r[4] for r in rows] + [0.0]
    cold_all = [r[6] for r in rows] + [r[7] for r in rows] + [0.0]
    ppl_min, ppl_max = data_range(ppl_all)
    cold_min, cold_max = data_range(cold_all)

    ppl_ticks = nice_ticks(ppl_min, ppl_max)
    cold_ticks = nice_ticks(cold_min, cold_max)
    ppl_min = min(ppl_min, ppl_ticks[0])
    ppl_max = max(ppl_max, ppl_ticks[-1])
    cold_min = min(cold_min, cold_ticks[0])
    cold_max = max(cold_max, cold_ticks[-1])

    def build_panel(x_left, xlim, ticks, title):
        ax = fig.add_axes(
            [x_left / width_pt, pad_bottom / height_pt, panel_w / width_pt, plot_h / height_pt],
            xlim=xlim,
            ylim=(n_rows - 0.5, -0.5),
            facecolor="none",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.spines["bottom"].set_linewidth(0.7)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=10.1, colors=GRAY, length=3, pad=2)
        ax.axvline(0.0, color=RULE, linewidth=0.8, linestyle="--", zorder=1)
        ax.text(
            0.5,
            1.03,
            title,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10.1,
            color=INK,
            weight="bold",
        )
        return ax

    ax_ppl = build_panel(x_ppl_left, (ppl_min, ppl_max), ppl_ticks, "PPL change (%)")
    ax_cold = build_panel(x_cold_left, (cold_min, cold_max), cold_ticks, "Cold requests (%)")

    for idx, (study_name, row_label, ppl_v, ppl_lo, ppl_hi, cold_v, cold_lo, cold_hi) in enumerate(rows):
        y_pt = pad_top + (idx + 0.5) * row_h
        color = BLUE if study_name == "matched" else RUST

        ax_bg.text(
            70,
            y_pt,
            row_label,
            ha="left",
            va="center",
            fontsize=10.1,
            color=INK,
        )

        for ax, val, lo, hi in ((ax_ppl, ppl_v, ppl_lo, ppl_hi), (ax_cold, cold_v, cold_lo, cold_hi)):
            ax.plot([lo, hi], [idx, idx], color=color, linewidth=1.2, zorder=2)
            ax.vlines([lo, hi], idx-.15, idx+.15, colors=color, linewidth=1, zorder=2)
            ax.scatter([val], [idx], s=25, marker="o" if study_name == "matched" else "s", color=color, edgecolors="white", linewidths=.4, zorder=3)

    write_pdf(fig, output, "WikiText-2 paired effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "pdf.fonttype": 42, "font.family": "DejaVu Sans", "savefig.bbox": None,
    }):
        draw_placement(directory / "verification_placement.pdf")
        draw_prefix(directory / "verification_prefix.pdf")
        draw_effects(directory / "verification_effects.pdf")


if __name__ == "__main__":
    main()
