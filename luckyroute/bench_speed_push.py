"""Phase B Speed-Push & Strict Apples-to-Apples 18k + 45k Long-Context Agent Benchmark.

Tests 4 concrete zero-weight-mutation systems upgrades on top of `taper_fast_bu_rp`
with STRICT apples-to-apples prefix-cache-hit alignment on BOTH 18k and ~45k contexts,
plus 5 coding/math/JSON executable correctness guards:

  M0: off                     (Stock R10 Baseline — strict cached 18k & 45k!)
  M1: taper_fast_bu_rp        (Current Champion: Fused Metal BU+RP + Head 2 m=1,2)
  M2: +WARM_NOSYNC_40L        (M1 + HotRoute-unlocked 1-CB/layer pipelined warm decode!)
  M3: +CoDesignPrefetch       (M2 + Adaptive=64, L2 min_score=0.55, max_pf=4/3, direct=0.75)
  M4: taper_turbo_bu_rp+All   (Rank-0+Rank-1 protected [0.55,0.90,1,1,1,1] + M3 stack)
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .bench_standard import (
    ALL_20_TASKS,
    ARTIFACTS_DIR,
    PLIST_PATH,
    SERVER_LOG,
    chat_req,
    load_hw_probe,
    parse_single_req_log,
    tail_server_log_since,
    verify_task,
    wait_ready,
)

PORT = 18003
CACHE_HIT_RE = re.compile(r"Prefix cache restore for \S+:\s+source=(\S+)\s+cached=(\d+)\s+suffix=(\d+)")

# 5 diverse executable correctness guards (3 Python + 1 Math + 1 JSON)
GUARD_TASKS = [
    ALL_20_TASKS[1],   # py_02_topo_sort
    ALL_20_TASKS[3],   # py_04_edit_distance
    ALL_20_TASKS[7],   # py_08_spiral_matrix
    ALL_20_TASKS[10],  # math_01_server_rack
    ALL_20_TASKS[19],  # json_05_multi_step
]


def build_codebase_prefix(target_chars: int) -> str:
    roots = [
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute"),
        Path("/Users/Shared/projects/moe-hotroute/docs"),
        Path("/Users/Shared/projects/crouter/lib"),
        Path("/Users/Shared/projects/crouter/providers"),
        Path("/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/omlx/patches/deepseek_v41"),
    ]
    seen = set()
    parts = ["Below is the repository snapshot for our long-context coding agent session:\n"]
    total = 0
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.glob("*")):
            if not p.is_file() or p.suffix not in (".py", ".js", ".sh", ".md"):
                continue
            if p.name in seen:
                continue
            seen.add(p.name)
            txt = p.read_text(encoding="utf-8", errors="replace")[:24000]
            parts.append(f"\n### FILE: {p.name}\n```\n{txt}\n```\n")
            total += len(txt)
            if total >= target_chars:
                return "".join(parts)
    return "".join(parts)


def parse_cache_hit(chunk: str) -> Tuple[int, int]:
    ms = list(CACHE_HIT_RE.finditer(chunk))
    if not ms:
        return 0, 0
    m = ms[-1]
    return int(m.group(2)), int(m.group(3))


def run_config(
    name: str,
    profile: str,
    extra_env: Dict[str, str],
    prefix_18k: str,
    prefix_45k: str,
    probe,
) -> Dict[str, Any]:
    with PLIST_PATH.open("rb") as f:
        pl = plistlib.load(f)
    env = os.environ.copy()
    for k, v in pl.get("EnvironmentVariables", {}).items():
        env[k] = str(v)
    # Reset any HotRoute / pipe / prefetch overrides cleanly first
    env["OMLX_HOTROUTE_PROFILE"] = profile
    env["OMLX_V41_PREFETCH_DEPTH"] = "1" if profile == "off" else "2"
    env["OMLX_V41_WARM_NOSYNC_40L"] = "0"
    env["OMLX_V41_MULTI_LAYER_CB"] = "0"
    for k, v in extra_env.items():
        env[k] = str(v)

    prog_args = list(pl["ProgramArguments"])
    cmd, skip = [], False
    for a in prog_args:
        if skip:
            skip = False
            continue
        if a == "--port":
            skip = True
            continue
        cmd.append(a)
    cmd.extend(["--port", str(PORT)])

    proc_log = ARTIFACTS_DIR / f"speedpush_{name}.log"
    lf = proc_log.open("w", encoding="utf-8")
    log_off = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    try:
        print(f"\n[SpeedPush] === Starting {name} (profile={profile}, extra={extra_env}) ===", flush=True)
        if not wait_ready(PORT, timeout_s=180.0):
            raise RuntimeError(f"omlx serve failed to start for {name}")
        time.sleep(2.5)
        _, log_off = tail_server_log_since(log_off)

        # Warmup
        _, _, _ = chat_req(PORT, [{"role": "user", "content": "OK"}], max_tokens=8)
        time.sleep(0.3)
        _, log_off = tail_server_log_since(log_off)

        # 1) 5 Executable Correctness Guards + Short-Context Speed
        guard_rows = []
        passed = 0
        for task in GUARD_TASKS:
            if probe is not None:
                probe.sample()
            txt, usage, wall_s = chat_req(PORT, [{"role": "user", "content": task["prompt"]}], max_tokens=400)
            hw = probe.sample() if probe is not None else {}
            time.sleep(0.15)
            chunk, log_off = tail_server_log_since(log_off)
            sm = parse_single_req_log(chunk)
            ok, note = verify_task(task, txt)
            if ok:
                passed += 1
            guard_rows.append({"id": task["id"], "passed": ok, "note": note, "gpu_w": hw.get("gpu_watts"), **sm})
            print(
                f"  [{name:22s}] {task['id']:20s}: {'PASS' if ok else 'FAIL'} | "
                f"tps={sm.get('server_tps', 0):5.1f} | hit={sm.get('moe_hit_pct', 0):5.1f}% | "
                f"mtp={sm.get('mtp_tok_per_cycle', 0):.2f} | ssd={sm.get('ssd_mb', 0):6.0f}MB | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )

        # Helper: Strictly fair cached long-context benchmark (Prime Turn 1 -> Measured Turn 2!)
        def run_long_ctx(tag: str, prefix_txt: str, question: str) -> Dict[str, Any]:
            sys_m = {"role": "system", "content": prefix_txt}
            # Prime prefix cache explicitly BEFORE timing
            _, _, dt_p = chat_req(PORT, [sys_m, {"role": "user", "content": "Reply ready."}], max_tokens=16)
            time.sleep(0.3)
            _, log_off_local = tail_server_log_since(log_off)
            # Measured turn (guaranteed prefix cache hit!)
            if probe is not None:
                probe.sample()
            _, u, dt = chat_req(PORT, [sys_m, {"role": "user", "content": question}], max_tokens=320)
            hw = probe.sample() if probe is not None else {}
            time.sleep(0.3)
            chunk, log_off_local = tail_server_log_since(log_off_local)
            sm = parse_single_req_log(chunk)
            cached_tok, suffix_tok = parse_cache_hit(chunk)
            res = {
                "tag": tag,
                "prompt_tokens": u.get("prompt_tokens", sm.get("prompt_tok", 0)),
                "cached_tokens": cached_tok,
                "suffix_tokens": suffix_tok,
                "completion_tokens": u.get("completion_tokens", 0),
                "wall_s": round(dt, 2),
                "prime_s": round(dt_p, 2),
                "gpu_w": hw.get("gpu_watts"),
                "system_w": hw.get("system_watts"),
                **sm,
            }
            print(
                f"  [{name:22s}] {tag:8s}: prompt={res['prompt_tokens']} (cached={cached_tok}, suf={suffix_tok}) -> "
                f"{res['completion_tokens']} tok in {dt:5.2f}s | server_tps={sm.get('server_tps')} | "
                f"hit={sm.get('moe_hit_pct')}% | mtp={sm.get('mtp_tok_per_cycle')} ({sm.get('mtp_accept_pct')}%) | "
                f"ssd={sm.get('ssd_mb')}MB | GPU={hw.get('gpu_watts')}W",
                flush=True,
            )
            return res, log_off_local

        lc18, log_off = run_long_ctx(
            "CTX_18K",
            prefix_18k,
            "Review `metal_kernels.py` and `omlx_plugin.py` above: give 4 concrete technical observations on how Stage 1 and Stage 2 guarantee zero extra SSD reads and how `has_cold` skips Stage 2.",
        )
        lc45, log_off = run_long_ctx(
            "CTX_45K",
            prefix_45k,
            "Compare how `omlx-runtime.sh`, `omlx-telemetry.py`, and `omlx_plugin.py` interact in this workspace. Provide a concise 4-point architecture summary and 2 concrete optimization ideas.",
        )

    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        lf.close()
        time.sleep(2.0)

    short_tps = [r["server_tps"] for r in guard_rows if r.get("server_tps")]
    return {
        "name": name,
        "profile": profile,
        "extra_env": extra_env,
        "guard_pass": f"{passed}/{len(GUARD_TASKS)}",
        "short_mean_tps": round(sum(short_tps) / max(len(short_tps), 1), 2),
        "short_peak_tps": round(max(short_tps), 2) if short_tps else 0.0,
        "guards": guard_rows,
        "ctx_18k": lc18,
        "ctx_45k": lc45,
    }


def main() -> None:
    t0 = time.perf_counter()
    probe = load_hw_probe()
    p18 = build_codebase_prefix(55000)   # ~18k tokens
    p45 = build_codebase_prefix(155000)  # ~42k-48k tokens
    print(f"[SpeedPush] Built prefixes: 18k={len(p18)} chars, 45k={len(p45)} chars", flush=True)

    configs: List[Tuple[str, str, Dict[str, str]]] = [
        ("M0_off_baseline", "off", {}),
        ("M1_fast_bu_rp", "taper_fast_bu_rp", {}),
        (
            "M2_plus_warm_pipe",
            "taper_fast_bu_rp",
            {"OMLX_V41_WARM_NOSYNC_40L": "1", "OMLX_V41_WARM_NOSYNC_STREAK": "2"},
        ),
        (
            "M3_plus_codesign_pf",
            "taper_fast_bu_rp",
            {
                "OMLX_V41_WARM_NOSYNC_40L": "1",
                "OMLX_V41_WARM_NOSYNC_STREAK": "2",
                "OMLX_V41_ADAPTIVE_PREFETCH": "64",
                "OMLX_V41_PREFETCH_MIN_SCORE": "0.50",
                "OMLX_V41_PREFETCH_MIN_SCORE_L2": "0.55",
                "OMLX_V41_PREFETCH_MAX": "4",
                "OMLX_V41_PREFETCH_L2_MAX": "3",
                "OMLX_V41_DIRECT_SLOT_MIN_SCORE": "0.75",
            },
        ),
        (
            "M4_turbo_bu_rp_all",
            "taper_turbo_bu_rp",
            {
                "OMLX_V41_WARM_NOSYNC_40L": "1",
                "OMLX_V41_WARM_NOSYNC_STREAK": "2",
                "OMLX_V41_ADAPTIVE_PREFETCH": "64",
                "OMLX_V41_PREFETCH_MIN_SCORE": "0.50",
                "OMLX_V41_PREFETCH_MIN_SCORE_L2": "0.55",
                "OMLX_V41_PREFETCH_MAX": "4",
                "OMLX_V41_PREFETCH_L2_MAX": "3",
                "OMLX_V41_DIRECT_SLOT_MIN_SCORE": "0.75",
            },
        ),
    ]

    out = {}
    for name, prof, extra in configs:
        out[name] = run_config(name, prof, extra, p18, p45, probe)

    out_path = ARTIFACTS_DIR / "speed_push_18k_45k_report.json"
    out_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "total_sec": round(time.perf_counter() - t0, 1), "results": out}, indent=2, ensure_ascii=False))
    print(f"\n[SpeedPush] DONE in {time.perf_counter() - t0:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
