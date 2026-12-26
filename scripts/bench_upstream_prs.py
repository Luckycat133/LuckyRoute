#!/usr/bin/env python3
"""Apples-to-apples Before (stock oMLX 0.8.9 dca25f1) vs After (PR branch) M2 Ultra benchmark.

Measures real end-to-end `omlx serve` throughput, TTFT, MTP tok/cycle, and greedy output
parity across all 4 locally installed frontier MoE models:
  1. Qwen4-35B-A3B-oQ4e-mtp (8-bit N-gram PLE)
  2. NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (Mistral-5 Nano 95B)
  3. Jundot-GLM-5.3-Flash-oQ4e-mtp (GLM-5.3-Flash)
  4. DeepSeek-V4.1-Flash-1214 (475 GB MoE + Engram SSD offload)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PYTHON_BIN = "/opt/homebrew/opt/omlx/libexec/bin/python3"
MODEL_DIR = "/Volumes/Models/omlx-models"
STOCK_REPO = os.environ.get("OMLX_STOCK_REPO", "/Users/jack/.gemini/antigravity/scratch/omlx")
DS_PR_REPO = os.environ.get("OMLX_DS_PR_REPO", "/Users/jack/.gemini/antigravity/scratch/omlx-wt-v41-r16")
GMQ_PR_REPO = os.environ.get("OMLX_GMQ_PR_REPO", "/Users/jack/.gemini/antigravity/scratch/omlx-wt-gmq-r6")
OUT_JSON = Path(
    os.environ.get(
        "OMLX_PR_BENCH_OUT",
        "/Users/Shared/projects/LuckyRoute/benchmarks/results/upstream_pr_ab_bench.json",
    )
)
PORT = 18011

MTP_RE = re.compile(
    r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+"
    r"accept=(\d+)/(\d+)\s+\(([\d.]+)%\).*?timing\[backbone=([\d.]+)ms\s+mtp=([\d.]+)ms"
)
DONE_RE = re.compile(
    r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)"
)

CODE_SNIPPET = """\
class RingBufferCache:
    def __init__(self, capacity: int, block_size: int = 64):
        self.capacity = capacity
        self.block_size = block_size
        self.entries = {}
        self.order = []
        self.hits = 0
        self.misses = 0

    def lookup(self, key: str):
        if key in self.entries:
            self.hits += 1
            self.order.remove(key)
            self.order.append(key)
            return self.entries[key]
        self.misses += 1
        return None

    def insert(self, key: str, value: bytes):
        if key in self.entries:
            self.entries[key] = value
            self.order.remove(key)
            self.order.append(key)
            return
        while len(self.order) >= self.capacity:
            oldest = self.order.pop(0)
            del self.entries[oldest]
        self.entries[key] = value
        self.order.append(key)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
"""

LONG_CONTEXT_PREFIX = "\n".join(
    [
        f"# Module shard {i}: synthetic systems specification for prefix cache testing\n"
        + CODE_SNIPPET.replace("RingBufferCache", f"RingBufferCacheV{i}")
        for i in range(10)
    ]
)

PROMPTS = [
    (
        "warmup",
        "Reply with the single word OK.",
        16,
    ),
    (
        "coding_warm",
        "Implement a thread-safe O(1) LRU Cache in Python using a doubly linked list with get, put, and delete methods. Output clean Python code only.",
        160,
    ),
    (
        "code_edit_burst",
        "Copy the exact Python class below verbatim, changing ONLY `hit_rate` to also return `(hits, misses)` as a 3-tuple and adding a one-line docstring to `lookup`. Output only the full Python code:\n\n```python\n"
        + CODE_SNIPPET
        + "```",
        220,
    ),
    (
        "prefix_prime",
        "Read the following codebase carefully and reply with READY:\n\n"
        + LONG_CONTEXT_PREFIX
        + "\n\nReply with READY.",
        16,
    ),
    (
        "prefix_short_suffix",
        "Read the following codebase carefully and reply with READY:\n\n"
        + LONG_CONTEXT_PREFIX
        + "\n\nWhich method updates self.hits? Answer in one short sentence.",
        48,
    ),
]

MODELS = [
    {
        "name": "Qwen4-35B-A3B-oQ4e-mtp",
        "pr_repo": GMQ_PR_REPO,
        "pr_label": "perf/glm-mistral-qwen4-r5-speed",
        "offload": False,
        "resident_fraction": 1.0,
        "engram_ssd": False,
    },
    {
        "name": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "pr_repo": GMQ_PR_REPO,
        "pr_label": "perf/glm-mistral-qwen4-r5-speed",
        "offload": False,
        "resident_fraction": 1.0,
        "engram_ssd": False,
    },
    {
        "name": "Jundot-GLM-5.3-Flash-oQ4e-mtp",
        "pr_repo": GMQ_PR_REPO,
        "pr_label": "perf/glm-mistral-qwen4-r5-speed",
        "offload": True,
        "resident_fraction": 0.72,
        "engram_ssd": False,
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214",
        "pr_repo": DS_PR_REPO,
        "pr_label": "perf/dsv41-r15-speed-push",
        "offload": True,
        "resident_fraction": 0.48,
        "engram_ssd": True,
    },
]


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"omlx exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"omlx did not become ready in {timeout_s}s")


def stream_chat(
    port: int, model: str, prompt: str, max_tokens: int
) -> Dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t_start) * 1000.0
    total_s = t_end - t_start
    gen_s = max(1e-6, t_end - (t_first or t_start))
    comp_toks = int(usage.get("completion_tokens") or len(chunks))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    decode_tps = max(0, comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / max(1e-6, total_s)
    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "client_decode_tps": round(decode_tps, 2),
        "text": "".join(chunks),
    }


def parse_log_chunk(chunk: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m_mtp = list(MTP_RE.finditer(chunk))
    if m_mtp:
        m = m_mtp[-1]
        out["mtp_tokens"] = int(m.group(3))
        out["mtp_cycles"] = int(m.group(4))
        out["mtp_tok_per_cycle"] = float(m.group(5))
        out["mtp_accept_pct"] = float(m.group(8))
        out["backbone_ms"] = float(m.group(9))
        out["mtp_ms"] = float(m.group(10))
    m_done = list(DONE_RE.finditer(chunk))
    if m_done:
        m = m_done[-1]
        out["server_tok_s"] = float(m.group(4))
    return out


def run_one(model_cfg: Dict[str, Any], repo_path: str, tag: str) -> Dict[str, Any]:
    model_name = model_cfg["name"]
    sha = subprocess.check_output(
        ["git", "-C", repo_path, "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    print(f"\n=== [{model_name}] {tag} ({repo_path} @ {sha}) ===", flush=True)

    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
    with tempfile.TemporaryDirectory(prefix=f"omlx_prbench_{safe_tag}_") as tmp:
        base_dir = Path(tmp) / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(tmp) / "server.log"
        ms = {
            "version": 4,
            "models": {
                model_name: {
                    "moe_expert_offload_enabled": bool(model_cfg["offload"]),
                    "moe_expert_offload_resident_fraction": float(model_cfg["resident_fraction"]),
                    "mtp_enabled": True,
                    "deepseek_v41_engram_ssd_offload": bool(model_cfg["engram_ssd"]),
                    "is_pinned": True,
                }
            },
        }
        (base_dir / "model_settings.json").write_text(json.dumps(ms, indent=2), encoding="utf-8")

        env = os.environ.copy()
        for k in list(env.keys()):
            if "STEER" in k.upper() or k.startswith("OMLX_HOTROUTE_") or k.startswith("OMLX_V41_"):
                env.pop(k, None)
        env["PYTHONPATH"] = repo_path
        env["HF_HUB_OFFLINE"] = "1"

        cmd = [
            PYTHON_BIN,
            "-m",
            "omlx.cli",
            "serve",
            "--model-dir",
            MODEL_DIR,
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--base-path",
            str(base_dir),
            "--paged-ssd-cache-dir",
            str(Path(tmp) / "ssd_kv"),
            "--log-level",
            "info",
        ]
        log_f = log_path.open("w+", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        results: Dict[str, Any] = {"tag": tag, "commit": sha, "prompts": {}}
        try:
            wait_ready(PORT, proc, timeout_s=180.0)
            for name, prompt, max_tok in PROMPTS:
                log_f.flush()
                pos = log_path.stat().st_size
                res = stream_chat(PORT, model_name, prompt, max_tok)
                time.sleep(0.3)
                log_f.flush()
                with log_path.open("r", encoding="utf-8", errors="ignore") as rf:
                    rf.seek(pos)
                    chunk = rf.read()
                res.update(parse_log_chunk(chunk))
                results["prompts"][name] = res
                print(
                    f"  {name:20s} | ttft={res['ttft_ms']:7.1f} ms | dec={res['client_decode_tps']:6.2f} tok/s "
                    f"| srv={res.get('server_tok_s', 0):6.2f} | t/cyc={res.get('mtp_tok_per_cycle', 0):.2f} "
                    f"| toks={res['completion_tokens']}",
                    flush=True,
                )
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()
            time.sleep(2.0)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--patched-only", action="store_true")
    args = parser.parse_args()

    selected = MODELS
    if args.models:
        selected = [m for m in MODELS if any(q.lower() in m["name"].lower() for q in args.models)]

    prev: Dict[str, Any] = {}
    if args.patched_only and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("models", {})

    all_out: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hardware": "Apple Mac Studio M2 Ultra (192 GB RAM, 76-core Gen-14 GPU)",
        "models": dict(prev),
    }

    for m in selected:
        if args.patched_only and m["name"] in prev:
            stock = prev[m["name"]]["stock"]
            print(f"\n=== [{m['name']}] reusing stock_0.8.9 baseline ({stock['commit']}) ===", flush=True)
        else:
            stock = run_one(m, STOCK_REPO, "stock_0.8.9")
        patched = run_one(m, m["pr_repo"], m["pr_label"])
        summary: Dict[str, Any] = {}
        for pname in ("coding_warm", "code_edit_burst", "prefix_short_suffix"):
            s = stock["prompts"][pname]
            p = patched["prompts"][pname]
            s_tps = s.get("server_tok_s") or s["client_decode_tps"]
            p_tps = p.get("server_tok_s") or p["client_decode_tps"]
            s_txt = s.get("text") or s.get("text_preview", "")
            p_txt = p.get("text") or p.get("text_preview", "")
            n_cmp = min(len(s_txt), len(p_txt))
            exact = (s_txt[:n_cmp] == p_txt[:n_cmp]) and (len(s_txt) == len(p_txt) if "text" in s else True)
            prefix_match = 0
            for a, b in zip(s_txt, p_txt):
                if a == b:
                    prefix_match += 1
                else:
                    break
            summary[pname] = {
                "stock_tps": s_tps,
                "patched_tps": p_tps,
                "speedup_x": round(p_tps / max(1e-6, s_tps), 3),
                "stock_ttft_ms": s["ttft_ms"],
                "patched_ttft_ms": p["ttft_ms"],
                "ttft_speedup_x": round(s["ttft_ms"] / max(1e-6, p["ttft_ms"]), 3),
                "stock_tok_per_cycle": s.get("mtp_tok_per_cycle"),
                "patched_tok_per_cycle": p.get("mtp_tok_per_cycle"),
                "exact_text_match": exact,
                "prefix_char_match": f"{prefix_match}/{n_cmp}",
            }
        for side in (stock, patched):
            for pd in side["prompts"].values():
                if "text" in pd:
                    pd["text_preview"] = pd.pop("text", "")[:160]
        all_out["models"][m["name"]] = {
            "stock": stock,
            "patched": patched,
            "comparison": summary,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY WRITTEN TO", OUT_JSON, "===", flush=True)
    for mname, mdata in all_out["models"].items():
        print(f"\n[{mname}]")
        for pname, cmp in mdata["comparison"].items():
            print(
                f"  {pname:20s}: {cmp['stock_tps']:6.2f} -> {cmp['patched_tps']:6.2f} tok/s ({cmp['speedup_x']:.2f}x) | "
                f"TTFT {cmp['stock_ttft_ms']:6.1f} -> {cmp['patched_ttft_ms']:6.1f} ms ({cmp['ttft_speedup_x']:.2f}x) | "
                f"exact={cmp['exact_text_match']} ({cmp['prefix_char_match']})"
            )


if __name__ == "__main__":
    main()
