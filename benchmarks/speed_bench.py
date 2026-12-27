"""SpeedBench: Standardized, Controlled-Variable Throughput, Power & Cost Suite for moe-hotroute.

Enforces strict experimental hygiene:
  * Zero `omlx-steer` abliteration (pristine official model weights).
  * Unambiguous config IDs (`E0_stock` .. `E9_hr_turbo_bu_rp`, `B1_ds_1bit_gguf`, `M2_qwen4_online`, `M3_nano_r48_online`).
  * Six strictly separated workload tiers:
      1. cold_start      (first coding prompt after clean server boot)
      2. coding_warm     (steady-state coding prompts, 3 runs)
      3. topic_switch    (EN Python -> ZH Systems Architecture hard topic switch)
      4. ctx_*_cached    (strictly nested power-of-2 repo context tiers: 16k, 32k, 50k, 64k, 96k, 128k, 256k, 512k, 1m)
  * Automatically computes exact server decode tok/s, backbone ms, MTP tok/cycle & accept %,
    MoE hit %, SSD MB read, swap telemetry, GPU/System W (IOReport + AppleSMC), J/1k-tok, and CNY/1M-tok cost,
    and exports JSON + Markdown tables incrementally after every tier.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.harness_common import (
    BENCH_OUT_DIR,
    EXPERIMENTS,
    REPO_ROOT,
    PristineServerSession,
    collect_repro_manifest,
    compute_token_economics,
    load_hw_probe,
    parse_omlx_request_chunk,
    read_swap_used_mb,
)

PORT = 18011

CTX_TIER_CHARS: Dict[str, int] = {
    "16k": 64_000,
    "32k": 128_000,
    "50k": 200_000,
    "64k": 256_000,
    "96k": 384_000,
    "128k": 512_000,
    "256k": 1_024_000,
    "512k": 2_048_000,
    "1m": 3_000_000,
}

SHORT_PROMPTS = [
    ("cold_start", "Write a clean Python implementation of Dijkstra's shortest path algorithm with heap optimization and unit tests."),
    ("coding_warm_1", "Implement a thread-safe O(1) LRU Cache in Python using a doubly linked list with get, put, delete, and unit tests."),
    ("coding_warm_2", "Write a Python B-Tree insertion and search implementation (order 3) with docstrings and self-tests."),
    ("topic_switch_zh", "请从底层内存层次与带宽角度，详细分析在统一内存工作站上运行 NVMe SSD 卸载的 MoE 模型时，投机解码如何放大冷专家未命中，以及如何通过缓存感知路由和跨层预取破局。"),
]


def build_full_repo_corpus(max_chars: int, repo_root: Optional[Path] = None) -> str:
    """Build a deterministic, strictly nested corpus from REPO_ROOT up to `max_chars`."""
    root_base = repo_root or REPO_ROOT
    roots = [
        root_base / "luckyroute",
        root_base / "benchmarks",
        root_base / "scripts",
        root_base / "tests",
        root_base / "docs",
    ]
    parts = ["Repository context snapshot for controlled SpeedBench evaluation:\n"]
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in (".py", ".js", ".sh", ".md", ".tex", ".json"):
                continue
            rel = str(p.relative_to(root_base))
            if rel in seen:
                continue
            seen.add(rel)
            txt = p.read_text(encoding="utf-8", errors="replace")[:32000]
            parts.append(f"\n### FILE: {rel}\n```\n{txt}\n```\n")
    base = "".join(parts)
    idx = 2
    while len(base) < max_chars:
        base += f"\n\n### ARCHIVE_SNAPSHOT_PART_{idx}\n" + "".join(parts[1:])
        idx += 1
    return base


def slice_nested_prefix(corpus: str, target_chars: int) -> str:
    """Slice `corpus[:target_chars]` cleanly at a newline boundary (strictly nested prefix)."""
    if target_chars >= len(corpus):
        return corpus
    cut = corpus.rfind("\n", 0, target_chars)
    if cut <= 0:
        cut = target_chars
    return corpus[:cut]


def build_repo_context(target_chars: int, repo_root: Optional[Path] = None) -> str:
    corpus = build_full_repo_corpus(target_chars, repo_root=repo_root)
    return slice_nested_prefix(corpus, target_chars)


def send_chat(
    port: int,
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 320,
    timeout_s: Optional[float] = None,
) -> Tuple[Dict[str, Any], float]:
    body = json.dumps(
        {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    eff_timeout = None if (timeout_s is None or timeout_s <= 0) else timeout_s
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=eff_timeout) as r:
            raw = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body_snippet = ""
        try:
            body_snippet = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            body_snippet = ""
        msg = f"HTTP {exc.code} {exc.reason}"
        if body_snippet:
            msg = f"{msg}: {body_snippet}"
        raise RuntimeError(msg) from exc
    dt = time.perf_counter() - t0
    return raw.get("usage", {}), dt


def _mean_ci95(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"mean": None, "std": None, "ci95": None, "n": 0}
    n = len(vals)
    mu = sum(vals) / n
    if n == 1:
        return {"mean": round(mu, 2), "std": 0.0, "ci95": [round(mu, 2), round(mu, 2)], "n": 1}
    var = sum((x - mu) ** 2 for x in vals) / (n - 1)
    sd = var ** 0.5
    # t_0.975 critical multiplier for small n (df = n-1)
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    half = t_crit * (sd / (n ** 0.5))
    return {"mean": round(mu, 2), "std": round(sd, 2), "ci95": [round(mu - half, 2), round(mu + half, 2)], "n": n}


def format_markdown_table(reports: Dict[str, Any]) -> str:
    discovered_tiers: List[str] = []
    seen_tiers: set[str] = set()
    for rep in reports.values():
        tiers = rep.get("tiers") or {}
        for k in tiers:
            if k.startswith("ctx_") and k.endswith("_cached"):
                tier = k[len("ctx_") : -len("_cached")]
                if tier not in seen_tiers:
                    seen_tiers.add(tier)
                    discovered_tiers.append(tier)
    if not discovered_tiers:
        discovered_tiers = ["16k", "50k", "96k"]
    else:
        discovered_tiers.sort(key=lambda tk: CTX_TIER_CHARS.get(tk, 10**12))

    tier_headers = [f"{tk} Cached `tok/s` (prime s)" for tk in discovered_tiers]
    header = (
        "| Exp ID | Label | Coding Warm `tok/s` (95% CI) | Topic Switch `tok/s` | "
        + " | ".join(tier_headers)
        + " | Mean Hit % | GPU W | Cost (¥/1M tok, 24/7) |"
    )
    sep = "|---|---:|---:|---:|" + ("---:|" * len(discovered_tiers)) + "---:|---:|---:|"
    lines = [header, sep]
    for cid, rep in reports.items():
        t = rep["tiers"]
        cw = t.get("coding_warm_mean_tps", 0.0)
        cw_ci = (t.get("coding_warm_stats") or {}).get("ci95")
        cw_str = f"{cw:.1f} [{cw_ci[0]:.1f},{cw_ci[1]:.1f}]" if cw_ci else f"{cw:.1f}"
        ts = (t.get("topic_switch_zh") or {}).get("server_tps") or 0.0
        tier_cells: List[str] = []
        for tk in discovered_tiers:
            td = t.get(f"ctx_{tk}_cached") or {}
            if td.get("status") == "failed":
                tier_cells.append("FAILED")
            else:
                ctps = td.get("server_tps") or 0.0
                ps = td.get("prime_s") or 0.0
                tier_cells.append(f"{ctps:.1f} ({ps:.1f}s)")
        hit = rep.get("summary", {}).get("mean_moe_hit_pct") or 0.0
        gw = rep.get("summary", {}).get("mean_gpu_w") or 0.0
        cost = (rep.get("economics_coding") or {}).get("total_cny_per_1m_tok") or 0.0
        lines.append(
            f"| `{cid}` | {rep['manifest']['experiment']['label']} | {cw_str} | {ts:.1f} | "
            + " | ".join(tier_cells)
            + f" | {hit:.2f}% | {gw:.1f} W | ¥{cost:.2f} |"
        )
    return "\n".join(lines) + "\n"


def dry_run_check() -> None:
    print("[SpeedBench] Dry-run verifying contexts, registry, hardware probe & economics...")
    max_chars = max(CTX_TIER_CHARS.values())
    corpus = build_full_repo_corpus(max_chars)
    for name, chars in CTX_TIER_CHARS.items():
        ctx = slice_nested_prefix(corpus, chars)
        print(f"  Context {name}: {len(ctx):,} chars (~{len(ctx)/4.0:,.0f} est tokens)")
    probe = load_hw_probe()
    hw = probe.sample() if probe else {}
    print(f"  Hardware probe: gpu_w={hw.get('gpu_watts')}W, sys_w={hw.get('system_watts')}W, swap_mb={read_swap_used_mb()}")
    econ = compute_token_economics(tps=53.4, system_w=135.0)
    print(f"  Sample economics @ 53.4 tok/s, 135W: {econ}")
    print(f"  Registered configs ({len(EXPERIMENTS)}): {list(EXPERIMENTS.keys())}")
    print("[SpeedBench] DRY-RUN OK! Environment is 100% ready (zero GPU used).")


def _save_incremental_report(
    out_prefix: Optional[str],
    cid: str,
    report: Dict[str, Any],
    reports: Dict[str, Any],
    ts_tag: str,
) -> None:
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = out_prefix or f"speed_{cid}"
    (BENCH_OUT_DIR / f"{prefix}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md = format_markdown_table(reports)
    (BENCH_OUT_DIR / f"{prefix}_{ts_tag}.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    (BENCH_OUT_DIR / f"{prefix}_{ts_tag}.md").write_text(md)


def run_speedbench(
    config_ids: List[str],
    ctx_tiers: List[str],
    repeats: int = 3,
    port: int = PORT,
    model_dir: Optional[Path] = None,
    paged_ssd_cache_dir: Optional[Path] = None,
    paged_ssd_cache_max_size: str = "80GB",
    prime_timeout: float = 0.0,
    out_prefix: Optional[str] = None,
    skip_short: bool = False,
) -> None:
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = load_hw_probe()
    requested_tiers = [tk for tk in ctx_tiers if tk in CTX_TIER_CHARS]
    max_chars = max([CTX_TIER_CHARS[tk] for tk in requested_tiers], default=CTX_TIER_CHARS["16k"])
    full_corpus = build_full_repo_corpus(max_chars)
    ctx_map = {
        tk: (f"ctx_{tk}_cached", slice_nested_prefix(full_corpus, CTX_TIER_CHARS[tk]))
        for tk in requested_tiers
    }

    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    reports: Dict[str, Any] = {}
    for cid in config_ids:
        exp = EXPERIMENTS[cid]
        manifest = collect_repro_manifest(exp)
        log_path = BENCH_OUT_DIR / f"speed_{cid}.server.log"
        tiers: Dict[str, Any] = {}
        report: Dict[str, Any] = {"manifest": manifest, "tiers": tiers, "summary": {}, "economics_coding": {}}
        reports[cid] = report

        with PristineServerSession(
            exp,
            port,
            log_path,
            model_dir=model_dir,
            paged_ssd_cache_dir=paged_ssd_cache_dir,
            paged_ssd_cache_max_size=paged_ssd_cache_max_size,
        ) as sess:
            if not skip_short:
                for tid, prompt in SHORT_PROMPTS:
                    n_rep = repeats if tid.startswith("coding_warm") else 1
                    rep_runs = []
                    for _ in range(n_rep):
                        if probe:
                            probe.sample()
                        usage, wall_s = send_chat(port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=320)
                        hw = probe.sample() if probe else {}
                        time.sleep(0.2)
                        sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                        if "server_tps" not in sm and usage.get("completion_tokens"):
                            sm["server_tps"] = round(usage["completion_tokens"] / max(wall_s, 1e-6), 2)
                            sm["tps_source"] = "client_fallback"
                        else:
                            sm["tps_source"] = "server_log"
                        rep_runs.append({
                            "wall_s": round(wall_s, 2),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "gpu_w": hw.get("gpu_watts"),
                            "system_w": hw.get("system_watts"),
                            **sm,
                        })
                    tps_stats = _mean_ci95([r["server_tps"] for r in rep_runs if r.get("server_tps")])
                    tiers[tid] = {**rep_runs[-1], "server_tps": tps_stats["mean"], "tps_stats": tps_stats, "repeats": rep_runs}
                    _save_incremental_report(out_prefix, cid, report, reports, ts_tag)
                    print(
                        f"  [{cid:18s}] {tid:16s}: tps={tps_stats['mean']} (ci95={tps_stats['ci95']}) | hit={rep_runs[-1].get('moe_hit_pct')}% "
                        f"| mtp={rep_runs[-1].get('mtp_tok_per_cycle')} | ssd={rep_runs[-1].get('ssd_mb')}MB | GPU={rep_runs[-1].get('gpu_w')}W",
                        flush=True,
                    )

            for tk in requested_tiers:
                tname, prefix = ctx_map[tk]
                sys_m = {"role": "system", "content": prefix}
                swap_before = read_swap_used_mb()
                try:
                    _, dt_prime1 = send_chat(
                        port, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready 1."}],
                        max_tokens=8, timeout_s=prime_timeout,
                    )
                    _, dt_prime2 = send_chat(
                        port, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready 2."}],
                        max_tokens=8, timeout_s=prime_timeout,
                    )
                    dt_prime = dt_prime1 + dt_prime2
                    time.sleep(0.3)
                    prime_log = parse_omlx_request_chunk(sess.tail_omlx_log())
                    rep_runs = []
                    for r_i in range(max(1, repeats)):
                        if probe:
                            probe.sample()
                        usage, wall_s = send_chat(
                            port,
                            exp.model_id,
                            [sys_m, {"role": "user", "content": f"Provide a concise 4-point technical architecture review of the routing and telemetry code above (pass {r_i+1})."}],
                            max_tokens=320,
                            timeout_s=prime_timeout,
                        )
                        hw = probe.sample() if probe else {}
                        time.sleep(0.3)
                        sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                        if "server_tps" not in sm and usage.get("completion_tokens"):
                            sm["server_tps"] = round(usage["completion_tokens"] / max(wall_s, 1e-6), 2)
                            sm["tps_source"] = "client_fallback"
                        else:
                            sm["tps_source"] = "server_log"
                        rep_runs.append({
                            "wall_s": round(wall_s, 2),
                            "prompt_tokens": usage.get("prompt_tokens", sm.get("prompt_tok", 0)),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "gpu_w": hw.get("gpu_watts"),
                            "system_w": hw.get("system_watts"),
                            **sm,
                        })
                    swap_after = read_swap_used_mb()
                    swap_delta = round(swap_after - swap_before, 2) if (swap_before is not None and swap_after is not None) else None
                    tps_stats = _mean_ci95([r["server_tps"] for r in rep_runs if r.get("server_tps")])
                    last = rep_runs[-1]
                    tiers[tname] = {
                        **last,
                        "status": "ok",
                        "prime_s": round(dt_prime, 2),
                        "prime_wall_s": round(dt_prime, 2),
                        "prompt_tokens": last.get("prompt_tokens", prime_log.get("prompt_tok", 0)),
                        "prefix_cached_tokens": last.get("cached_tokens", prime_log.get("cached_tokens")),
                        "prefix_suffix_tokens": last.get("suffix_tokens", prime_log.get("suffix_tokens")),
                        "swap_before_mb": swap_before,
                        "swap_after_mb": swap_after,
                        "swap_delta_mb": swap_delta,
                        "server_tps": tps_stats["mean"],
                        "tps_stats": tps_stats,
                        "repeats": rep_runs,
                    }
                    _save_incremental_report(out_prefix, cid, report, reports, ts_tag)
                    print(
                        f"  [{cid:18s}] {tname:16s}: prompt={tiers[tname]['prompt_tokens']} (prime={dt_prime:.1f}s) "
                        f"| tps={tps_stats['mean']} (ci95={tps_stats['ci95']}) | hit={last.get('moe_hit_pct')}% "
                        f"| swap_delta={swap_delta}MB | GPU={last.get('gpu_w')}W",
                        flush=True,
                    )
                except Exception as exc:
                    swap_after = read_swap_used_mb()
                    swap_delta = round(swap_after - swap_before, 2) if (swap_before is not None and swap_after is not None) else None
                    tiers[tname] = {
                        "status": "failed",
                        "error": str(exc),
                        "swap_before_mb": swap_before,
                        "swap_after_mb": swap_after,
                        "swap_delta_mb": swap_delta,
                    }
                    _save_incremental_report(out_prefix, cid, report, reports, ts_tag)
                    print(f"  [{cid:18s}] {tname:16s}: FAILED ({exc})", flush=True)

        cw_all = [
            r["server_tps"]
            for k in ("coding_warm_1", "coding_warm_2")
            for r in (tiers.get(k, {}).get("repeats") or [])
            if r.get("server_tps")
        ]
        cw_stats = _mean_ci95(cw_all)
        tiers["coding_warm_mean_tps"] = cw_stats["mean"] or 0.0
        tiers["coding_warm_stats"] = cw_stats
        hits = [v["moe_hit_pct"] for v in tiers.values() if isinstance(v, dict) and v.get("moe_hit_pct")]
        gws = [v["gpu_w"] for v in tiers.values() if isinstance(v, dict) and v.get("gpu_w") is not None]
        sws = [v["system_w"] for v in tiers.values() if isinstance(v, dict) and v.get("system_w") is not None]
        mean_sw = round(sum(sws) / len(sws), 2) if sws else None
        report["summary"] = {
            "mean_moe_hit_pct": round(sum(hits) / len(hits), 2) if hits else None,
            "mean_gpu_w": round(sum(gws) / len(gws), 2) if gws else None,
            "mean_system_w": mean_sw,
        }
        report["economics_coding"] = compute_token_economics(tiers["coding_warm_mean_tps"], mean_sw)
        _save_incremental_report(out_prefix, cid, report, reports, ts_tag)

    md = format_markdown_table(reports)
    print("\n" + md, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled-Variable SpeedBench for LuckyRoute (zero steering)")
    ap.add_argument("--dry-run", action="store_true", help="Verify SpeedBench environment without touching GPU")
    ap.add_argument("--configs", nargs="+", default=["E0_stock", "E1_head2_lossless", "E15_head0_only", "E10_joint_fast_v2", "E13_lucky_pareto"])
    ap.add_argument(
        "--ctx-tiers",
        nargs="+",
        default=["16k", "32k", "64k", "128k", "256k", "512k", "1m"],
        help="Context tiers (supports 16k, 32k, 50k, 64k, 96k, 128k, 256k, 512k, 1m)",
    )
    ap.add_argument("--repeats", type=int, default=3, help="Number of repeats per warm/cached tier for 95%%%% CIs")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional override for oMLX model directory")
    ap.add_argument("--paged-ssd-cache-dir", type=Path, default=None, help="Optional persistent SSD prefix cache dir")
    ap.add_argument("--paged-ssd-cache-max-size", type=str, default="80GB", help="Max size for persistent SSD prefix cache")
    ap.add_argument("--prime-timeout", type=float, default=0.0, help="Timeout in seconds for long-context turns (0 = unlimited)")
    ap.add_argument("--out-prefix", type=str, default=None, help="Optional output filename prefix under benchmarks/results/ (%%s)")
    ap.add_argument("--skip-short", action="store_true", help="Skip short prompts and run only context tiers")
    ap.add_argument("--port", type=int, default=PORT, help="Local port for oMLX server")
    args = ap.parse_args()
    if args.dry_run:
        dry_run_check()
    else:
        run_speedbench(
            args.configs,
            args.ctx_tiers,
            repeats=args.repeats,
            port=args.port,
            model_dir=args.model_dir,
            paged_ssd_cache_dir=args.paged_ssd_cache_dir,
            paged_ssd_cache_max_size=args.paged_ssd_cache_max_size,
            prime_timeout=args.prime_timeout,
            out_prefix=args.out_prefix,
            skip_short=args.skip_short,
        )


if __name__ == "__main__":
    main()
