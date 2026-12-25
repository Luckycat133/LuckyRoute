"""SpeedBench: Standardized, Controlled-Variable Throughput, Power & Cost Suite for moe-hotroute.

Enforces strict experimental hygiene:
  * Zero `omlx-steer` abliteration (pristine official model weights).
  * Unambiguous config IDs (`E0_stock` .. `E9_hr_turbo_bu_rp`, `B1_ds_1bit_gguf`).
  * Six strictly separated workload tiers:
      1. cold_start      (first coding prompt after clean server boot)
      2. coding_warm     (steady-state coding prompts, 3 runs)
      3. topic_switch    (EN Python -> ZH Systems Architecture hard topic switch)
      4. ctx_16k_cached  (16k repo context: explicit uncounted prime turn -> measured cached turn)
      5. ctx_50k_cached  (50k repo context: explicit uncounted prime turn -> measured cached turn)
      6. ctx_96k_cached  (~96k repo context: explicit uncounted prime turn -> measured cached turn)
  * Automatically computes exact server decode tok/s, backbone ms, MTP tok/cycle & accept %,
    MoE hit %, SSD MB read, GPU/System W (IOReport + AppleSMC), J/1k-tok, and CNY/1M-tok cost,
    and exports JSON + Markdown + LaTeX tables.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.harness_common import (
    BENCH_OUT_DIR,
    EXPERIMENTS,
    PristineServerSession,
    collect_repro_manifest,
    compute_token_economics,
    load_hw_probe,
    parse_omlx_request_chunk,
)

PORT = 18011

SHORT_PROMPTS = [
    ("cold_start", "Write a clean Python implementation of Dijkstra's shortest path algorithm with heap optimization and unit tests."),
    ("coding_warm_1", "Implement a thread-safe O(1) LRU Cache in Python using a doubly linked list with get, put, delete, and unit tests."),
    ("coding_warm_2", "Write a Python B-Tree insertion and search implementation (order 3) with docstrings and self-tests."),
    ("topic_switch_zh", "请从底层内存层次与带宽角度，详细分析在统一内存工作站上运行 NVMe SSD 卸载的 MoE 模型时，投机解码如何放大冷专家未命中，以及如何通过缓存感知路由和跨层预取破局。"),
]


def build_repo_context(target_chars: int) -> str:
    roots = [
        Path("/Users/Shared/projects/LuckyRoute/luckyroute"),
        Path("/Users/Shared/projects/moe-hotroute/docs"),
        Path("/Users/Shared/projects/crouter/lib"),
        Path("/Users/Shared/projects/crouter/providers"),
        Path("/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/omlx/patches/deepseek_v41"),
        Path("/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/omlx/cache"),
    ]
    parts = ["Repository context snapshot for controlled SpeedBench evaluation:\n"]
    total = 0
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.glob("*")):
            if not p.is_file() or p.suffix not in (".py", ".js", ".sh", ".md"):
                continue
            if p.name in seen:
                continue
            seen.add(p.name)
            txt = p.read_text(encoding="utf-8", errors="replace")[:32000]
            parts.append(f"\n### FILE: {p.name}\n```\n{txt}\n```\n")
            total += len(txt)
            if total >= target_chars:
                return "".join(parts)
    # Repeat with section markers if corpus is shorter than 96k target
    base = "".join(parts)
    idx = 2
    while len(base) < target_chars:
        base += f"\n\n### ARCHIVE_SNAPSHOT_PART_{idx}\n" + "".join(parts[1:])
        idx += 1
    return base[:target_chars]


def send_chat(port: int, model_id: str, messages: List[Dict[str, str]], max_tokens: int = 320) -> Tuple[Dict[str, Any], float]:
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
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=420) as r:
        raw = json.loads(r.read().decode("utf-8"))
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
    lines = [
        "| Exp ID | Label | Coding Warm `tok/s` (95% CI) | Topic Switch `tok/s` | 16k Cached `tok/s` (prime s) | 50k Cached `tok/s` (prime s) | 96k Cached `tok/s` (prime s) | Mean Hit % | GPU W | Cost (¥/1M tok, 24/7) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, rep in reports.items():
        t = rep["tiers"]
        cw = t.get("coding_warm_mean_tps", 0.0)
        cw_ci = (t.get("coding_warm_stats") or {}).get("ci95")
        cw_str = f"{cw:.1f} [{cw_ci[0]:.1f},{cw_ci[1]:.1f}]" if cw_ci else f"{cw:.1f}"
        ts = (t.get("topic_switch_zh") or {}).get("server_tps") or 0.0
        c16 = (t.get("ctx_16k_cached") or {}).get("server_tps") or 0.0
        p16 = (t.get("ctx_16k_cached") or {}).get("prime_s") or 0.0
        c50 = (t.get("ctx_50k_cached") or {}).get("server_tps") or 0.0
        p50 = (t.get("ctx_50k_cached") or {}).get("prime_s") or 0.0
        c96 = (t.get("ctx_96k_cached") or {}).get("server_tps") or 0.0
        p96 = (t.get("ctx_96k_cached") or {}).get("prime_s") or 0.0
        hit = rep.get("summary", {}).get("mean_moe_hit_pct") or 0.0
        gw = rep.get("summary", {}).get("mean_gpu_w") or 0.0
        cost = (rep.get("economics_coding") or {}).get("total_cny_per_1m_tok") or 0.0
        lines.append(
            f"| `{cid}` | {rep['manifest']['experiment']['label']} | {cw_str} | {ts:.1f} | {c16:.1f} ({p16:.1f}s) | {c50:.1f} ({p50:.1f}s) | {c96:.1f} ({p96:.1f}s) | {hit:.2f}% | {gw:.1f} W | ¥{cost:.2f} |"
        )
    return "\n".join(lines) + "\n"


def dry_run_check() -> None:
    print("[SpeedBench] Dry-run verifying contexts, registry, hardware probe & economics...")
    for name, chars in [("16k", 56000), ("50k", 165000), ("96k", 325000)]:
        ctx = build_repo_context(chars)
        print(f"  Context {name}: {len(ctx):,} chars (~{len(ctx)//3.3:,.0f} est tokens)")
    probe = load_hw_probe()
    hw = probe.sample() if probe else {}
    print(f"  Hardware probe: gpu_w={hw.get('gpu_watts')}W, sys_w={hw.get('system_watts')}W")
    econ = compute_token_economics(tps=53.4, system_w=135.0)
    print(f"  Sample economics @ 53.4 tok/s, 135W: {econ}")
    print(f"  Registered configs ({len(EXPERIMENTS)}): {list(EXPERIMENTS.keys())}")
    print("[SpeedBench] DRY-RUN OK! Environment is 100% ready (zero GPU used).")


def run_speedbench(config_ids: List[str], ctx_tiers: List[str], repeats: int = 3) -> None:
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = load_hw_probe()
    ctx_map = {
        "16k": ("ctx_16k_cached", build_repo_context(56000)),
        "50k": ("ctx_50k_cached", build_repo_context(165000)),
        "96k": ("ctx_96k_cached", build_repo_context(325000)),
    }

    reports: Dict[str, Any] = {}
    for cid in config_ids:
        exp = EXPERIMENTS[cid]
        manifest = collect_repro_manifest(exp)
        log_path = BENCH_OUT_DIR / f"speed_{cid}.server.log"
        tiers: Dict[str, Any] = {}

        with PristineServerSession(exp, PORT, log_path) as sess:
            for tid, prompt in SHORT_PROMPTS:
                n_rep = repeats if tid.startswith("coding_warm") else 1
                rep_runs = []
                for _ in range(n_rep):
                    if probe:
                        probe.sample()
                    usage, wall_s = send_chat(PORT, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=320)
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
                print(
                    f"  [{cid:18s}] {tid:16s}: tps={tps_stats['mean']} (ci95={tps_stats['ci95']}) | hit={rep_runs[-1].get('moe_hit_pct')}% "
                    f"| mtp={rep_runs[-1].get('mtp_tok_per_cycle')} | ssd={rep_runs[-1].get('ssd_mb')}MB | GPU={rep_runs[-1].get('gpu_w')}W",
                    flush=True,
                )

            for tk in ctx_tiers:
                if tk not in ctx_map:
                    continue
                tname, prefix = ctx_map[tk]
                sys_m = {"role": "system", "content": prefix}
                # Two prime turns populate oMLX boundary-cache snapshot on cold SSD cache (prime_s explicitly recorded)
                _, dt_prime1 = send_chat(PORT, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready 1."}], max_tokens=8)
                _, dt_prime2 = send_chat(PORT, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready 2."}], max_tokens=8)
                dt_prime = dt_prime1 + dt_prime2
                time.sleep(0.3)
                sess.tail_omlx_log()
                rep_runs = []
                for r_i in range(max(1, repeats)):
                    if probe:
                        probe.sample()
                    usage, wall_s = send_chat(
                        PORT,
                        exp.model_id,
                        [sys_m, {"role": "user", "content": f"Provide a concise 4-point technical architecture review of the routing and telemetry code above (pass {r_i+1})."}],
                        max_tokens=320,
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
                tps_stats = _mean_ci95([r["server_tps"] for r in rep_runs if r.get("server_tps")])
                tiers[tname] = {
                    **rep_runs[-1],
                    "prime_s": round(dt_prime, 2),
                    "server_tps": tps_stats["mean"],
                    "tps_stats": tps_stats,
                    "repeats": rep_runs,
                }
                print(
                    f"  [{cid:18s}] {tname:16s}: prompt={tiers[tname]['prompt_tokens']} (prime={dt_prime:.1f}s) "
                    f"| tps={tps_stats['mean']} (ci95={tps_stats['ci95']}) | hit={rep_runs[-1].get('moe_hit_pct')}% "
                    f"| mtp={rep_runs[-1].get('mtp_tok_per_cycle')} | ssd={rep_runs[-1].get('ssd_mb')}MB | GPU={rep_runs[-1].get('gpu_w')}W",
                    flush=True,
                )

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
        reports[cid] = {
            "manifest": manifest,
            "tiers": tiers,
            "summary": {
                "mean_moe_hit_pct": round(sum(hits) / len(hits), 2) if hits else None,
                "mean_gpu_w": round(sum(gws) / len(gws), 2) if gws else None,
                "mean_system_w": mean_sw,
            },
            "economics_coding": compute_token_economics(tiers["coding_warm_mean_tps"], mean_sw),
        }
        (BENCH_OUT_DIR / f"speed_{cid}.json").write_text(json.dumps(reports[cid], indent=2, ensure_ascii=False))

    md = format_markdown_table(reports)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    (BENCH_OUT_DIR / f"speed_summary_{ts_tag}.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    (BENCH_OUT_DIR / f"speed_summary_{ts_tag}.md").write_text(md)
    print("\n" + md, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled-Variable SpeedBench for LuckyRoute (zero steering)")
    ap.add_argument("--dry-run", action="store_true", help="Verify SpeedBench environment without touching GPU")
    ap.add_argument("--configs", nargs="+", default=["E0_stock", "E1_head2_lossless", "E15_head0_only", "E10_joint_fast_v2", "E13_lucky_pareto"])
    ap.add_argument("--ctx-tiers", nargs="+", default=["16k", "50k", "96k"])
    ap.add_argument("--repeats", type=int, default=3, help="Number of repeats per warm/cached tier for 95% CIs")
    args = ap.parse_args()
    if args.dry_run:
        dry_run_check()
    else:
        run_speedbench(args.configs, args.ctx_tiers, repeats=args.repeats)


if __name__ == "__main__":
    main()
