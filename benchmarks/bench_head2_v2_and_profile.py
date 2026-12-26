"""Controlled live A/B benchmark: Head 2 v1 (hidden residual) vs Head 2 v2 (DirectLogitRes)
plus 40-layer OMLX_V41_PROFILE=1 bottleneck breakdown on pristine DeepSeek-V4.1-Flash-1214.

ZERO omlx-steer abliteration. Runs via PristineServerSession.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.harness_common import (
    ARTIFACTS_DIR,
    BENCH_OUT_DIR,
    CODESIGN_PF_ENV,
    ExperimentConfig,
    PristineServerSession,
    collect_repro_manifest,
    load_hw_probe,
    parse_omlx_request_chunk,
)
from benchmarks.speed_bench import build_repo_context, send_chat

PORT = 18012
PROF_PATH = Path(os.environ.get("LUCKYROUTE_PROFILE_JSON", str(Path(__file__).resolve().parents[1] / "artifacts/v41_profile.json")))
H2_V1 = str(ARTIFACTS_DIR / "hotroute_head2_v1.safetensors")
H2_V2 = str(ARTIFACTS_DIR / "hotroute_head2.safetensors")

PROMPTS = [
    ("coding_1", "Implement a thread-safe O(1) LRU Cache in Python using a doubly linked list with get, put, delete, and unit tests."),
    ("coding_2", "Write a Python B-Tree insertion and search implementation (order 3) with docstrings and self-tests."),
    ("topic_zh", "请从底层内存层次与带宽角度，详细分析在统一内存工作站上运行 NVMe SSD 卸载的 MoE 模型时，投机解码如何放大冷专家未命中，以及如何通过缓存感知路由和跨层预取破局。"),
]


def run_config(exp: ExperimentConfig, ctx16: str, ctx50: str, probe, ctx_list: List[str] = ("ctx16k", "ctx50k")) -> Dict[str, Any]:
    log_path = BENCH_OUT_DIR / f"ab_{exp.exp_id}.server.log"
    out: Dict[str, Any] = {"manifest": collect_repro_manifest(exp), "runs": {}}
    with PristineServerSession(exp, PORT, log_path) as sess:
        for pid, prompt in PROMPTS:
            if probe:
                probe.sample()
            usage, dt = send_chat(PORT, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=320)
            hw = probe.sample() if probe else {}
            time.sleep(0.25)
            sm = parse_omlx_request_chunk(sess.tail_omlx_log())
            out["runs"][pid] = {
                "wall_s": round(dt, 2),
                "completion_tokens": usage.get("completion_tokens", 0),
                "gpu_w": hw.get("gpu_watts"),
                "system_w": hw.get("system_watts"),
                **sm,
            }
            print(
                f"  [{exp.exp_id:18s}] {pid:10s}: tps={sm.get('server_tps')} | hit={sm.get('moe_hit_pct')}% "
                f"| misses={sm.get('moe_misses')} | ssd={sm.get('ssd_mb')}MB | mtp={sm.get('mtp_tok_per_cycle')} | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )

        ctx_pairs = [("ctx16k", ctx16), ("ctx50k", ctx50)]
        for cname, prefix in ctx_pairs:
            if cname not in ctx_list:
                continue
            sys_m = {"role": "system", "content": prefix}
            _, dt_p = send_chat(PORT, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready."}], max_tokens=16)
            time.sleep(0.3)
            sess.tail_omlx_log()
            if probe:
                probe.sample()
            usage, dt = send_chat(
                PORT,
                exp.model_id,
                [sys_m, {"role": "user", "content": "Provide a concise 4-point technical architecture review of the routing and telemetry code above."}],
                max_tokens=320,
            )
            hw = probe.sample() if probe else {}
            time.sleep(0.3)
            sm = parse_omlx_request_chunk(sess.tail_omlx_log())
            out["runs"][cname] = {
                "prime_s": round(dt_p, 2),
                "wall_s": round(dt, 2),
                "prompt_tokens": usage.get("prompt_tokens", sm.get("prompt_tok", 0)),
                "completion_tokens": usage.get("completion_tokens", 0),
                "gpu_w": hw.get("gpu_watts"),
                "system_w": hw.get("system_watts"),
                **sm,
            }
            print(
                f"  [{exp.exp_id:18s}] {cname:10s}: prompt={out['runs'][cname]['prompt_tokens']} "
                f"(cached={sm.get('cached_tokens')}) | tps={sm.get('server_tps')} | hit={sm.get('moe_hit_pct')}% "
                f"| misses={sm.get('moe_misses')} | ssd={sm.get('ssd_mb')}MB | mtp={sm.get('mtp_tok_per_cycle')} | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )
    return out


def main() -> None:
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = load_hw_probe()
    ctx16 = build_repo_context(56000)
    ctx50 = build_repo_context(165000)

    configs: List[ExperimentConfig] = [
        ExperimentConfig(
            exp_id="E1_lossless_h2v1",
            label="Lossless Head 2 v1 (rank-32 hidden)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="prefetch_only",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V1},
        ),
        ExperimentConfig(
            exp_id="E1_lossless_h2v2",
            label="Lossless Head 2 v2 (DirectLogitRes)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="prefetch_only",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2},
        ),
        ExperimentConfig(
            exp_id="E8_champ_h2v1",
            label="Champion E8 + Head 2 v1",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="taper_fast_bu_rp",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V1},
        ),
        ExperimentConfig(
            exp_id="E8_champ_h2v2",
            label="Champion E8 + Head 2 v2 (DirectLogitRes)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="taper_fast_bu_rp",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2},
        ),
    ]

    results: Dict[str, Any] = {}
    for exp in configs:
        print(f"\n=== Running {exp.exp_id}: {exp.label} ===", flush=True)
        ctxs = ("ctx16k",) if exp.exp_id.startswith("E1_") else ("ctx16k", "ctx50k")
        results[exp.exp_id] = run_config(exp, ctx16, ctx50, probe, ctx_list=list(ctxs))

    # Diagnostic 40-layer profile pass on Champion E8 + Head 2 v2
    print("\n=== Diagnostic 40-Layer Profile Pass (E8 + Head 2 v2, OMLX_V41_PROFILE=1) ===", flush=True)
    if PROF_PATH.exists():
        PROF_PATH.unlink()
    prof_exp = ExperimentConfig(
        exp_id="E8_champ_h2v2_prof",
        label="Profile E8 + Head 2 v2",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_fast_bu_rp",
        extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2, "OMLX_V41_PROFILE": "1"},
    )
    run_config(prof_exp, ctx16, ctx50, probe, ctx_list=["ctx16k", "ctx50k"])
    prof_data = None
    if PROF_PATH.exists():
        dst = BENCH_OUT_DIR / "v41_profile_e8_h2v2.json"
        shutil.copy2(PROF_PATH, dst)
        prof_data = json.loads(dst.read_text())
        print("\n--- 40-Layer Bottleneck Breakdown (E8 + Head 2 v2) ---", flush=True)
        calls = max(prof_data.get("calls", 1), 1)
        print(
            f"calls={calls} hit_calls={prof_data['hit_calls']} miss_calls={prof_data['miss_calls']} "
            f"misses_total={prof_data['misses_total']} | L2 hits={prof_data['l2_hits']} ssd_misses={prof_data['l2_ssd_misses']}",
            flush=True,
        )
        print(
            f"t_block_total={prof_data['t_block_total_ms']:.1f}ms | t_attn={prof_data['t_attn_ms']:.1f}ms "
            f"| t_gate_sync={prof_data['t_gate_sync_ms']:.1f}ms | t_io={prof_data['t_io_total_ms']:.1f}ms "
            f"| t_moe_submit={prof_data['t_moe_submit_ms']:.1f}ms | t_hc_post={prof_data['t_hc_post_ms']:.1f}ms",
            flush=True,
        )
        plm = prof_data["per_layer_misses"]
        ranked = sorted(enumerate(plm), key=lambda kv: kv[1], reverse=True)
        print("Top 12 miss layers:", [(f"L{l:02d}", m) for l, m in ranked[:12]], flush=True)  # noqa: E741
        print("Per-layer misses [L00..L39]:", plm, flush=True)

    out_file = BENCH_OUT_DIR / "head2_v1_vs_v2_ab_report.json"
    out_file.write_text(json.dumps({"results": results, "profile_e8_h2v2": prof_data}, indent=2, ensure_ascii=False))
    print(f"\nSaved full A/B + profile report to {out_file}", flush=True)


if __name__ == "__main__":
    main()
