"""End-to-end live `omlx serve` DSpark MTP verification for moe-hotroute.

Launches the exact production `omlx serve` binary on localhost:18001 with production
plist env vars, sends 3 identical real coding & reasoning requests (measuring real
DSpark MTP acceptance rate, tok/cycle, MoE hit rate, SSD MB fetched, wall-clock
HTTP tok/s, and Apple Silicon GPU/System power) across:
  1. exact (stock R10 baseline, OMLX_HOTROUTE_PROFILE=off, PREFETCH_DEPTH=1)
  2. taper_bal_red (HotRoute Balanced, PREFETCH_DEPTH=2)
  3. taper_fast_red (HotRoute Fast, PREFETCH_DEPTH=2)

Always terminates its temporary `omlx serve` subprocess cleanly in `finally:`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import plistlib
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict

PLIST_PATH = Path(os.environ.get("OMLX_PLIST_PATH", str(Path.home() / ".omlx/local.omlx.serve.plist")))
REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
TELEMETRY_PY = Path(os.environ["OMLX_TELEMETRY_PY"]) if os.environ.get("OMLX_TELEMETRY_PY") else None
PORT = 18001

MTP_RE = re.compile(
    r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+"
    r"accept=(\d+)/(\d+)\s+\(([\d.]+)%\)"
)
MOE_RE = re.compile(
    r"MoE offload:\s+request=(\S+)\s+hit_rate=([\d.]+)%\s+hits=(\d+)\s+misses=(\d+)\s+"
    r"fetched=([\d.]+)\s+MB"
)
DONE_RE = re.compile(
    r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)"
)

PROMPTS = [
    (
        "code_dijkstra",
        "Write a clean, well-typed Python implementation of Dijkstra's shortest path algorithm "
        "with path reconstruction and a small self-test asserting correctness on a 6-node weighted graph.",
    ),
    (
        "code_cache_lru",
        "Implement a thread-safe O(1) LRU Cache in Python using a custom doubly-linked list "
        "(without OrderedDict) supporting get, put, delete, and stats(), plus unit test assertions.",
    ),
    (
        "zh_arch_design",
        "请从系统架构角度详细分析：在 192GB 统一内存 Mac Studio 上部署 475GB MoE 模型并开启 NVMe SSD 专家卸载时，"
        "为什么多 Token 预测（MTP）在冷未命中率达到 8% 时反而会出现带宽放大效应？请给出 4 条可落地的工程优化建议。",
    ),
]


def load_hw_probe():
    try:
        spec = importlib.util.spec_from_file_location("omlx_telemetry", str(TELEMETRY_PY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        probe = mod.AppleHardwareProbe()
        probe.sample()
        return probe
    except Exception:
        return None


def wait_ready(port: int, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("data"):
                        return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def send_chat(port: int, prompt: str, max_tokens: int = 320) -> Dict[str, Any]:
    body = json.dumps(
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": prompt}],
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
    with urllib.request.urlopen(req, timeout=240) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = raw["choices"][0]["message"]
    content = choice.get("content") or ""
    usage = raw.get("usage", {})
    return {
        "wall_s": round(dt, 2),
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "content_len": len(content),
        "preview": content[:140].replace("\n", " "),
    }


def run_mode(profile: str, prefetch_depth: int, probe) -> Dict[str, Any]:
    with PLIST_PATH.open("rb") as f:
        pl = plistlib.load(f)
    env = os.environ.copy()
    for k, v in pl.get("EnvironmentVariables", {}).items():
        env[k] = str(v)
    env["OMLX_HOTROUTE_PROFILE"] = profile
    env["OMLX_V41_PREFETCH_DEPTH"] = str(prefetch_depth)
    # Build command from plist ProgramArguments, overriding --port
    prog_args = list(pl["ProgramArguments"])
    cmd = []
    skip_next = False
    for a in prog_args:
        if skip_next:
            skip_next = False
            continue
        if a == "--port":
            skip_next = True
            continue
        cmd.append(a)
    cmd.extend(["--port", str(PORT)])

    log_path = ARTIFACTS_DIR / f"e2e_omlx_{profile}.log"
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        print(f"\n[E2E] Starting omlx serve (profile={profile}, pf_depth={prefetch_depth}) on :{PORT}...", flush=True)
        if not wait_ready(PORT, timeout_s=180.0):
            raise RuntimeError(f"omlx serve failed to become ready for profile={profile}")
        time.sleep(3.0)  # let initial hot-load settle

        runs = []
        for pid, prompt in PROMPTS:
            if probe is not None:
                probe.sample()
            res = send_chat(PORT, prompt, max_tokens=320)
            hw = probe.sample() if probe is not None else {}
            res["id"] = pid
            res["gpu_w"] = hw.get("gpu_watts")
            res["system_w"] = hw.get("system_watts")
            runs.append(res)
            print(
                f"  [{profile:14s}] {pid:14s}: {res['completion_tokens']:3d} tok in {res['wall_s']:5.2f}s "
                f"({res['completion_tokens']/max(res['wall_s'],1e-6):5.1f} wall tok/s) | GPU={res['gpu_w']}W",
                flush=True,
            )
        time.sleep(1.0)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_f.close()
        time.sleep(2.0)

    # Parse exact oMLX server log metrics (MTP accept, tok/cycle, MoE hit_rate, fetched MB, decode tok/s)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    mtp_matches = [
        {
            "tokens": int(m.group(3)),
            "cycles": int(m.group(4)),
            "tok_per_cycle": float(m.group(5)),
            "accept_pct": float(m.group(8)),
        }
        for m in MTP_RE.finditer(log_txt)
    ]
    moe_matches = [
        {
            "hit_rate_pct": float(m.group(2)),
            "hits": int(m.group(3)),
            "misses": int(m.group(4)),
            "fetched_mb": float(m.group(5)),
        }
        for m in MOE_RE.finditer(log_txt)
    ]
    done_matches = [
        {
            "tokens": int(m.group(2)),
            "sec": float(m.group(3)),
            "tps": float(m.group(4)),
        }
        for m in DONE_RE.finditer(log_txt)
    ]
    hotroute_loaded = "[HotRoute] Activated" in log_txt
    print(
        f"  [{profile:14s}] SERVER LOG: hotroute_loaded={hotroute_loaded} | "
        f"MTP tok/cyc={[m['tok_per_cycle'] for m in mtp_matches]} accept%={[m['accept_pct'] for m in mtp_matches]} | "
        f"MoE hit%={[m['hit_rate_pct'] for m in moe_matches]} fetchedMB={[m['fetched_mb'] for m in moe_matches]} | "
        f"decode tok/s={[d['tps'] for d in done_matches]}",
        flush=True,
    )
    return {
        "profile": profile,
        "prefetch_depth": prefetch_depth,
        "hotroute_loaded": hotroute_loaded,
        "requests": runs,
        "mtp": mtp_matches,
        "moe": moe_matches,
        "decode": done_matches,
    }


def main() -> None:
    probe = load_hw_probe()
    out = {}
    for prof, pf_d in [("off", 1), ("taper_bal_red", 2), ("taper_fast_red", 2)]:
        out[prof] = run_mode(prof, pf_d, probe)
    report_path = ARTIFACTS_DIR / "e2e_omlx_mtp_report.json"
    report_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[E2E] Saved full end-to-end oMLX DSpark MTP report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
