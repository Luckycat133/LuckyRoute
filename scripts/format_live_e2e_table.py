#!/usr/bin/env python3
"""Format live M2 Ultra E2E benchmark JSON into Markdown and LaTeX table snippets.

Reads output JSON produced by `scripts/bench_vnext_e2e.py` (such as
`benchmarks/results/vnext_e2e_m2ultra.json` or
`benchmarks/results/vnext_e2e_fullstack_m2ultra.json`) and emits:
  1. A publication-grade Markdown summary (including mode/env provenance).
  2. A clean `booktabs` LaTeX table snippet ready for Section 6 of
     `docs/paper/luckyroute_paper.tex`, showing decode tok/s, speedup vs
     lossless, TTFT, SSD MB/tok, cache hit %, and exact mode/env provenance.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

MODE_LABELS: Dict[str, str] = {
    "stock_omlx_089": "Stock oMLX 0.8.9",
    "lossless_kernels_only": "Lossless kernels only",
    "kernels_plus_luckyroute_calibrated": "Kernels + LuckyRoute (cal.)",
    "kernels_plus_luckyroute_entropy_clique": "Kernels + Entropy/Clique",
    "kernels_plus_luckyroute_elastic_k": "Kernels + Elastic-$k$",
    "kernels_plus_luckyroute_zero_shot_online": "Kernels + Zero-shot online",
}

ENV_KEY_SHORT: Dict[str, str] = {
    "OMLX_HOTROUTE_PROFILE": "profile",
    "OMLX_HOTROUTE_ENTROPY_GATE": "entropy_gate",
    "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "zero_shot",
    "OMLX_HOTROUTE_CLIQUE_PREFETCH": "clique",
    "OMLX_V41_PREFETCH_DEPTH": "prefetch_d",
    "OMLX_HOTROUTE_ELASTIC_K": "elastic_k",
}

_TEX_ESCAPE_MAP = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_TEX_ESCAPE_RE = re.compile(r"[\\&%$#_{}~^]")


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters in plain strings."""
    return _TEX_ESCAPE_RE.sub(lambda m: _TEX_ESCAPE_MAP[m.group(0)], str(text))


def _compute_total_completion_tokens(mode_data: Dict[str, Any]) -> Optional[int]:
    prompts = mode_data.get("prompts") or {}
    if not isinstance(prompts, dict) or not prompts:
        return None
    measured_tokens = 0
    all_tokens = 0
    has_measured = False
    for pdata in prompts.values():
        if not isinstance(pdata, dict):
            continue
        tok = pdata.get("completion_tokens")
        if tok is None:
            tok = pdata.get("server_tokens")
        if isinstance(tok, (int, float)):
            all_tokens += int(tok)
            if pdata.get("measured", True):
                measured_tokens += int(tok)
                has_measured = True
    if has_measured and measured_tokens > 0:
        return measured_tokens
    return all_tokens if all_tokens > 0 else None


def _compute_ssd_mb_per_tok(mode_data: Dict[str, Any]) -> Optional[float]:
    summary = mode_data.get("summary") or {}
    total_ssd = summary.get("total_ssd_mb_read")
    if total_ssd is None:
        return None
    total_tok = _compute_total_completion_tokens(mode_data)
    if not total_tok or total_tok <= 0:
        return None
    return float(total_ssd) / float(total_tok)


def format_env_provenance(env_overrides: Optional[Dict[str, Any]]) -> str:
    """Format env_overrides into a compact, deterministic provenance string."""
    if not env_overrides:
        return "default"
    parts: List[str] = []
    for key in sorted(env_overrides.keys()):
        short = ENV_KEY_SHORT.get(key, key.lower())
        parts.append(f"{short}={env_overrides[key]}")
    return ", ".join(parts)


def _find_lossless_baseline_tps(modes_map: Dict[str, Any]) -> Optional[float]:
    for candidate in ("lossless_kernels_only", "stock_omlx_089"):
        summary = (modes_map.get(candidate) or {}).get("summary") or {}
        tps = summary.get("mean_tok_s")
        if isinstance(tps, (int, float)) and tps > 0:
            return float(tps)
    return None


def _extract_repo_provenance(manifest: Dict[str, Any]) -> Tuple[str, str, str, str]:
    repos = manifest.get("repos") or {}
    lr = (repos.get("luckyroute") or {}).get("commit", "unknown")
    stock = (repos.get("stock_omlx") or {}).get("commit", "unknown")
    opt = repos.get("optimized_kernels_omlx") or {}
    opt_str = opt.get("commit") or opt.get("status") or "installed"
    hw = manifest.get("hardware") or {}
    cpu = hw.get("cpu_brand", "Apple Silicon")
    mem_gb = None
    if isinstance(hw.get("memory_bytes"), (int, float)) and hw["memory_bytes"] > 0:
        mem_gb = round(hw["memory_bytes"] / (1024**3))
    hw_str = f"{cpu} ({mem_gb} GB)" if mem_gb else str(cpu)
    return str(lr), str(stock), str(opt_str), hw_str


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Render a publication-grade Markdown summary with provenance."""
    manifest = report.get("manifest") or {}
    ts = manifest.get("timestamp_utc", "unknown")
    port = manifest.get("port", "unknown")
    lr_sha, stock_sha, opt_sha, hw_str = _extract_repo_provenance(manifest)

    lines: List[str] = [
        "# LuckyRoute Live E2E Benchmark Summary",
        "",
        f"- **Timestamp (UTC)**: `{ts}`",
        f"- **Hardware**: `{hw_str}`",
        f"- **Port**: `{port}`",
        f"- **Repos**: LuckyRoute=`{lr_sha}`, stock_omlx=`{stock_sha}`, kernels=`{opt_sha}`",
        "",
    ]

    for model_name, model_data in (report.get("models") or {}).items():
        modes_map = model_data.get("modes") or {}
        base_tps = _find_lossless_baseline_tps(modes_map)
        lines.extend(
            [
                f"## {model_name}",
                "",
                "| Mode | Decode tok/s | Speedup vs Lossless | TTFT (ms) | SSD MB/tok | RAM Hit % | Env Provenance |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for mode_name, mdata in modes_map.items():
            s = mdata.get("summary") or {}
            tps = s.get("mean_tok_s")
            ttft = s.get("mean_ttft_ms")
            hit = s.get("mean_moe_hit_pct")
            ssd_per_tok = _compute_ssd_mb_per_tok(mdata)
            env_str = format_env_provenance(mdata.get("env_overrides"))

            speedup_str = (
                f"{float(tps) / base_tps:.2f}x"
                if (isinstance(tps, (int, float)) and base_tps and base_tps > 0)
                else "-"
            )
            lines.append(
                f"| `{mode_name}` "
                f"| {f'{float(tps):.2f}' if isinstance(tps, (int, float)) else '-'} "
                f"| {speedup_str} "
                f"| {f'{float(ttft):.1f}' if isinstance(ttft, (int, float)) else '-'} "
                f"| {f'{ssd_per_tok:.1f}' if ssd_per_tok is not None else '-'} "
                f"| {f'{float(hit):.2f}%' if isinstance(hit, (int, float)) else '-'} "
                f"| `{env_str}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_latex_table(report: Dict[str, Any]) -> str:
    """Render a booktabs LaTeX table snippet for Section 6 of luckyroute_paper.tex."""
    manifest = report.get("manifest") or {}
    ts = escape_latex(manifest.get("timestamp_utc", "unknown"))
    lr_sha, stock_sha, opt_sha, hw_str = _extract_repo_provenance(manifest)
    prov_note = escape_latex(
        f"{hw_str}; LuckyRoute {lr_sha}, stock oMLX {stock_sha}, kernels {opt_sha}, UTC {ts}."
    )

    lines: List[str] = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Live M2 Ultra E2E decode throughput, speedup over lossless baseline, TTFT, SSD I/O per token, MoE RAM hit rate, and mode/environment provenance. "
        + prov_note
        + r"}",
        r"\label{tab:live_e2e_m2ultra}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrl@{}}",
        r"\toprule",
        r"Model & Mode & tok/s & Speedup & TTFT (ms) & SSD MB/tok & Hit (\%) & Env provenance \\",
        r"\midrule",
    ]

    models_items: Iterable[Tuple[str, Dict[str, Any]]] = (report.get("models") or {}).items()
    for model_name, model_data in models_items:
        modes_map = model_data.get("modes") or {}
        base_tps = _find_lossless_baseline_tps(modes_map)
        model_tex = escape_latex(model_name)

        for mode_name, mdata in modes_map.items():
            s = mdata.get("summary") or {}
            tps = s.get("mean_tok_s")
            ttft = s.get("mean_ttft_ms")
            hit = s.get("mean_moe_hit_pct")
            ssd_per_tok = _compute_ssd_mb_per_tok(mdata)
            mode_tex = escape_latex(MODE_LABELS.get(mode_name, mode_name))
            env_tex = escape_latex(format_env_provenance(mdata.get("env_overrides")))

            tps_str = f"{float(tps):.2f}" if isinstance(tps, (int, float)) else "---"
            if isinstance(tps, (int, float)) and base_tps and base_tps > 0:
                spd_str = f"{float(tps) / base_tps:.2f}$\\times$"
            else:
                spd_str = "---"
            ttft_str = f"{float(ttft):.1f}" if isinstance(ttft, (int, float)) else "---"
            ssd_str = f"{ssd_per_tok:.1f}" if ssd_per_tok is not None else "---"
            hit_str = f"{float(hit):.2f}" if isinstance(hit, (int, float)) else "---"

            lines.append(
                f"{model_tex} & {mode_tex} & {tps_str} & {spd_str} & {ttft_str} & {ssd_str} & {hit_str} & \\texttt{{{env_tex}}} \\\\"
            )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def format_report(report: Dict[str, Any]) -> str:
    """Return combined Markdown summary and LaTeX table snippet."""
    md = format_markdown_summary(report)
    tex = format_latex_table(report)
    return f"{md}\n```latex\n{tex}```\n"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Format live E2E benchmark JSON into Markdown and LaTeX tables."
    )
    ap.add_argument("input_json", type=Path, help="Path to live E2E benchmark JSON")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional Markdown output path")
    ap.add_argument("--out-tex", type=Path, default=None, help="Optional LaTeX snippet output path")
    ap.add_argument(
        "--format",
        choices=("both", "md", "latex"),
        default="both",
        help="Output format for stdout when --out-md/--out-tex are not set",
    )
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    report = json.loads(args.input_json.read_text(encoding="utf-8"))
    md = format_markdown_summary(report)
    tex = format_latex_table(report)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_tex is not None:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(tex, encoding="utf-8")

    if args.format == "md":
        sys.stdout.write(md)
    elif args.format == "latex":
        sys.stdout.write(tex)
    else:
        sys.stdout.write(f"{md}\n{tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
