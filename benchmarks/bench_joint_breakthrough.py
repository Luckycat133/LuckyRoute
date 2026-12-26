"""Head-to-Head Live Hardware Validation of HotRoute-Joint (Head 0 + Head 1 + Head 2 v2)
on pristine 475 GB DeepSeek-V4.1-Flash-1214 (ZERO omlx-steer abliteration).

Evaluates:
  * 5 executable Python / Math / JSON correctness guards (same strict guards as Speed-Push)
  * Warm coding & hard EN->ZH topic switch
  * Strict prefix-cached 18k & 55k long-context coding agent turns (BOTH code-gen & architecture review)
  * Exact server tok/s, MTP tok/cycle & accept %, MoE hit %, SSD MB read, GPU/System W
  * 40-layer OMLX_V41_PROFILE=1 breakdown on the winning Joint configuration
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.harness_common import (
    ARTIFACTS_DIR,
    BENCH_OUT_DIR,
    CODESIGN_PF_ENV,
    ExperimentConfig,
    PristineServerSession,
    collect_repro_manifest,
    compute_token_economics,
    load_hw_probe,
    parse_omlx_request_chunk,
)
from benchmarks.speed_bench import build_repo_context

import urllib.request

PORT = 18013
PROF_PATH = Path(os.environ.get("LUCKYROUTE_PROFILE_JSON", str(Path(__file__).resolve().parents[1] / "artifacts/v41_profile.json")))
H2_V2 = str(ARTIFACTS_DIR / "hotroute_head2.safetensors")


def chat_full(port: int, model_id: str, messages: List[Dict[str, str]], max_tokens: int = 384) -> Tuple[str, Dict[str, Any], float]:
    body = json.dumps(
        {"model": model_id, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": False}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=360) as r:
        raw = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = raw["choices"][0]["message"].get("content") or ""
    return txt, raw.get("usage", {}), dt


def _extract_code(txt: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, re.S)
    return m.group(1) if m else txt


def _run_py_check(code: str, test_snippet: str) -> bool:
    prog = _extract_code(code) + "\n\n" + test_snippet + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(prog)
        p = tf.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=6)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        Path(p).unlink(missing_ok=True)


GUARDS = [
    (
        "py_lru",
        "Write a clean Python class `LRUCache(capacity: int)` with O(1) `get(key)` (returns -1 if missing) and `put(key, value)`. Output ONLY a single ```python block.",
        "c = LRUCache(2)\nc.put(1,10); c.put(2,20); assert c.get(1)==10\nc.put(3,30); assert c.get(2)==-1; assert c.get(3)==30\nc.put(4,40); assert c.get(1)==-1; assert c.get(3)==30; assert c.get(4)==40\n",
        "py",
    ),
    (
        "py_dijkstra",
        "Write a Python function `shortest_paths(graph: dict, start)` where `graph[u]` is a list of `(v, weight)` pairs, returning dict of shortest distances from `start`. Output ONLY a single ```python block.",
        "g = {'A':[('B',4),('C',1)],'B':[('D',1)],'C':[('B',2),('D',5)],'D':[]}\nd = shortest_paths(g,'A')\nassert d['A']==0 and d['C']==1 and d['B']==3 and d['D']==4\n",
        "py",
    ),
    (
        "py_merge_iv",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging all overlapping intervals. Output ONLY a single ```python block.",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\n",
        "py",
    ),
    (
        "math_mod",
        "Compute (17^23 + 31*19) mod 97 step by step concisely and end with `FINAL: <integer>`.",
        str((pow(17, 23, 97) + 31 * 19) % 97),
        "math",
    ),
    (
        "json_strict",
        'Return ONLY a valid JSON object (no markdown fences) with exact keys: "algorithm" ("HotRoute"), "heads" (integer 3), "layers" (array [0, 20, 39]), "lossless_base" (boolean true).',
        None,
        "json",
    ),
]


def check_guard(kind: str, txt: str, checker: Any) -> bool:
    if kind == "py":
        return _run_py_check(txt, checker)
    if kind == "math":
        m = re.search(r"FINAL:\s*(-?\d+)", txt)
        if m:
            return m.group(1) == checker
        nums = re.findall(r"-?\d+", txt)
        return bool(nums and nums[-1] == checker)
    if kind == "json":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.S)
        try:
            obj = json.loads(cleaned)
            return (
                obj.get("algorithm") == "HotRoute"
                and obj.get("heads") == 3
                and obj.get("layers") == [0, 20, 39]
                and obj.get("lossless_base") is True
            )
        except Exception:
            return False
    return False


def run_one(exp: ExperimentConfig, ctx16: str, ctx50: str, probe) -> Dict[str, Any]:
    log_path = BENCH_OUT_DIR / f"joint_{exp.exp_id}.server.log"
    out: Dict[str, Any] = {"manifest": collect_repro_manifest(exp), "guards": {}, "runs": {}}
    passed = 0
    short_tps = []

    with PristineServerSession(exp, PORT, log_path) as sess:
        # 1. 5 executable guards (also naturally warms up active slots)
        for gid, prompt, checker, kind in GUARDS:
            if probe:
                probe.sample()
            txt, u, dt = chat_full(PORT, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=420)
            hw = probe.sample() if probe else {}
            time.sleep(0.2)
            sm = parse_omlx_request_chunk(sess.tail_omlx_log())
            ok = check_guard(kind, txt, checker)
            if ok:
                passed += 1
            if sm.get("server_tps"):
                short_tps.append(sm["server_tps"])
            out["guards"][gid] = {"passed": ok, "wall_s": round(dt, 2), "gpu_w": hw.get("gpu_watts"), "system_w": hw.get("system_watts"), **sm}
            print(
                f"  [{exp.exp_id:20s}] {gid:12s}: {'PASS' if ok else 'FAIL'} | tps={sm.get('server_tps')} "
                f"| hit={sm.get('moe_hit_pct')}% | misses={sm.get('moe_misses')} | ssd={sm.get('ssd_mb')}MB "
                f"| mtp={sm.get('mtp_tok_per_cycle')} | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )

        # 2. Warm long coding + EN->ZH topic switch
        extra_prompts = [
            ("coding_warm", "Write a clean Python B-Tree (order 3) with insert, search, and comprehensive self-tests."),
            ("topic_zh", "请从统一内存带宽与投机解码机制出发，详细分析为何必须把按层 KL 敏感度、常驻槽位分配与缓存感知路由联合优化。"),
        ]
        for pid, prompt in extra_prompts:
            if probe:
                probe.sample()
            _, u, dt = chat_full(PORT, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=360)
            hw = probe.sample() if probe else {}
            time.sleep(0.2)
            sm = parse_omlx_request_chunk(sess.tail_omlx_log())
            if sm.get("server_tps"):
                short_tps.append(sm["server_tps"])
            out["runs"][pid] = {"wall_s": round(dt, 2), "gpu_w": hw.get("gpu_watts"), "system_w": hw.get("system_watts"), **sm}
            print(
                f"  [{exp.exp_id:20s}] {pid:12s}: tps={sm.get('server_tps')} | hit={sm.get('moe_hit_pct')}% "
                f"| misses={sm.get('moe_misses')} | ssd={sm.get('ssd_mb')}MB | mtp={sm.get('mtp_tok_per_cycle')} | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )

        # 3. Strict cached 18k + 55k coding agent turns (2-prime boundary cache guarantee)
        for cname, prefix, q_prompt in [
            ("ctx18k_code", ctx16, "Write a clean Python helper function `summarize_profile(report: dict) -> str` tailored to the benchmark structures above, with type hints and docstring."),
            ("ctx55k_code", ctx50, "Write a clean Python utility `verify_hotroute_invariants(profile_path: str) -> bool` that checks all budget conservation and monotonicity invariants for the codebase above."),
            ("ctx55k_review", ctx50, "Provide a concise 4-point technical architecture review of the routing and telemetry code above."),
        ]:
            sys_m = {"role": "system", "content": prefix}
            chat_full(PORT, exp.model_id, [sys_m, {"role": "user", "content": "Reply ready."}], max_tokens=8)
            time.sleep(0.2)
            sess.tail_omlx_log()
            if probe:
                probe.sample()
            _, u, dt = chat_full(PORT, exp.model_id, [sys_m, {"role": "user", "content": q_prompt}], max_tokens=320)
            hw = probe.sample() if probe else {}
            time.sleep(0.25)
            sm = parse_omlx_request_chunk(sess.tail_omlx_log())
            out["runs"][cname] = {
                "wall_s": round(dt, 2),
                "prompt_tokens": u.get("prompt_tokens", sm.get("prompt_tok", 0)),
                "gpu_w": hw.get("gpu_watts"),
                "system_w": hw.get("system_watts"),
                **sm,
            }
            print(
                f"  [{exp.exp_id:20s}] {cname:12s}: prompt={out['runs'][cname]['prompt_tokens']} (cached={sm.get('cached_tokens')}) "
                f"| tps={sm.get('server_tps')} | hit={sm.get('moe_hit_pct')}% | misses={sm.get('moe_misses')} "
                f"| ssd={sm.get('ssd_mb')}MB | mtp={sm.get('mtp_tok_per_cycle')} | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )

    all_recs = list(out["guards"].values()) + list(out["runs"].values())
    total_misses = sum(r.get("moe_misses", 0) for r in all_recs)
    total_ssd_gb = sum(r.get("ssd_mb", 0.0) for r in all_recs) / 1024.0
    mean_short = round(sum(short_tps) / max(len(short_tps), 1), 2)
    peak_tps = max([r.get("server_tps") or 0.0 for r in all_recs])
    sys_ws = [r["system_w"] for r in all_recs if r.get("system_w") is not None]
    mean_sw = round(sum(sys_ws) / len(sys_ws), 1) if sys_ws else 135.0
    out["summary"] = {
        "guards_passed": f"{passed}/{len(GUARDS)}",
        "short_mean_tps": mean_short,
        "peak_tps": peak_tps,
        "ctx18k_code_tps": out["runs"]["ctx18k_code"].get("server_tps"),
        "ctx55k_code_tps": out["runs"]["ctx55k_code"].get("server_tps"),
        "ctx55k_review_tps": out["runs"]["ctx55k_review"].get("server_tps"),
        "total_misses": total_misses,
        "total_ssd_gb": round(total_ssd_gb, 2),
        "economics_55k_code": compute_token_economics(out["runs"]["ctx55k_code"].get("server_tps") or mean_short, mean_sw),
    }
    print(f"  >>> SUMMARY [{exp.exp_id}]: {out['summary']}", flush=True)
    return out


def main() -> None:
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = load_hw_probe()
    ctx16 = build_repo_context(56000)
    ctx50 = build_repo_context(165000)

    configs = [
        ExperimentConfig(
            exp_id="E8_champ_ref",
            label="Champion E8 (MoE-CORE v2 + taper_fast_bu_rp)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="taper_fast_bu_rp",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2},
        ),
        ExperimentConfig(
            exp_id="E10_joint_fast_v2",
            label="HotRoute-Joint Fast v2 (Head 0+1+2v2)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="joint_fast_v2",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2},
        ),
        ExperimentConfig(
            exp_id="E11_joint_turbo_v2",
            label="HotRoute-Joint Turbo v2 (Head 0+1+2v2)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="joint_turbo_v2",
            extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2},
        ),
        ExperimentConfig(
            exp_id="E12_joint_max_nosync",
            label="HotRoute-Joint Max v2 + WarmNoSync(streak=10)",
            backend="omlx",
            model_id="DeepSeek-V4.1-Flash-1214",
            hotroute_profile="joint_max_v2",
            extra_env={
                **CODESIGN_PF_ENV,
                "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2,
                "OMLX_V41_WARM_NOSYNC_40L": "1",
                "OMLX_V41_WARM_NOSYNC_STREAK": "10",
            },
        ),
    ]

    results: Dict[str, Any] = {}
    for exp in configs:
        print(f"\n=== Running {exp.exp_id}: {exp.label} ===", flush=True)
        results[exp.exp_id] = run_one(exp, ctx16, ctx50, probe)

    # Run a quick 40L profile on E11_joint_turbo_v2 to verify per-layer misses!
    print("\n=== Diagnostic 40L Profile on E11_joint_turbo_v2 ===", flush=True)
    if PROF_PATH.exists():
        PROF_PATH.unlink()
    prof_exp = ExperimentConfig(
        exp_id="E11_joint_turbo_prof",
        label="Profile E11_joint_turbo_v2",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="joint_turbo_v2",
        extra_env={**CODESIGN_PF_ENV, "OMLX_HOTROUTE_HEAD2_WEIGHTS": H2_V2, "OMLX_V41_PROFILE": "1"},
    )
    run_one(prof_exp, ctx16, ctx50, probe)
    prof_data = None
    if PROF_PATH.exists():
        dst = BENCH_OUT_DIR / "v41_profile_e11_joint_turbo.json"
        shutil.copy2(PROF_PATH, dst)
        prof_data = json.loads(dst.read_text())
        print(
            f"PROFILE E11: calls={prof_data['calls']} hit_calls={prof_data['hit_calls']} miss_calls={prof_data['miss_calls']} "
            f"misses={prof_data['misses_total']} | t_block={prof_data['t_block_total_ms']:.1f}ms "
            f"| t_gate_sync={prof_data['t_gate_sync_ms']:.1f}ms | t_io={prof_data['t_io_total_ms']:.1f}ms",
            flush=True,
        )
        print("Per-layer misses [L00..L39]:", prof_data["per_layer_misses"], flush=True)

    out_path = BENCH_OUT_DIR / "joint_breakthrough_report.json"
    out_path.write_text(json.dumps({"results": results, "profile_e11": prof_data}, indent=2, ensure_ascii=False))
    print(f"\nSaved Joint Breakthrough report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
