#!/usr/bin/env python3
"""Clean Round-4 zero_shot_online benchmark runner for oMLX 0.8.9."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench_vnext_e2e import DEFAULT_PROMPTS as VNEXT_DEFAULT_PROMPTS

OMLX_PYTHON = Path("/opt/homebrew/opt/omlx/libexec/bin/python3")

TOPIC_SWITCH_ZH_PROMPT = (
    "请从底层内存层次与带宽角度，详细分析在统一内存工作站上运行 NVMe SSD 卸载的 MoE 模型时，"
    "投机解码如何放大冷专家未命中，以及如何通过缓存感知路由和跨层预取破局。"
)

DEFAULT_MODEL_DIR = Path(os.environ.get("OMLX_MODEL_DIR", str(Path.home() / ".omlx" / "models")))

DEFAULT_MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "glm53": {
        "tag": "glm53_r4_online_clean",
        "model_key": "glm53",
        "model_id": "Jundot-GLM-5.3-Flash-oQ4e-mtp",
        "port": 18011,
        "output_path": REPO_ROOT / "benchmarks/results/omlx089_r4_glm53_online_clean.json",
        "resident_fraction": 0.48,
    },
    "nano95": {
        "tag": "nano95_r4_online_clean",
        "model_key": "nano95",
        "model_id": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "port": 18012,
        "output_path": REPO_ROOT / "benchmarks/results/omlx089_r4_nano95_online_clean.json",
        "resident_fraction": 0.48,
    },
}

ZERO_SHOT_ONLINE_ENV: Dict[str, str] = {
    "OMLX_HOTROUTE_REPO": str(REPO_ROOT),
    "OMLX_HOTROUTE_PROFILE": "zero_shot_online",
    "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1",
    "OMLX_HOTROUTE_ENTROPY_GATE": "1",
    "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
    "OMLX_HOTROUTE_CAUSAL_UNION": "1",
    "OMLX_HOTROUTE_PREFILL_BYPASS_NB": "16",
}


@dataclass(frozen=True)
class Round4Prompt:
    name: str
    content: str
    max_tokens: int
    measured: bool


def build_round4_prompts() -> List[Round4Prompt]:
    return [
        Round4Prompt(name="warmup", content="Reply with the single word OK.", max_tokens=16, measured=False),
        Round4Prompt(name="coding_warm", content=VNEXT_DEFAULT_PROMPTS[1].content, max_tokens=160, measured=True),
        Round4Prompt(name="code_edit_burst", content=VNEXT_DEFAULT_PROMPTS[2].content, max_tokens=200, measured=True),
        Round4Prompt(name="topic_switch_zh", content=TOPIC_SWITCH_ZH_PROMPT, max_tokens=160, measured=True),
        Round4Prompt(name="prefix_prime", content=VNEXT_DEFAULT_PROMPTS[4].content, max_tokens=16, measured=False),
        Round4Prompt(name="prefix_suffix", content=VNEXT_DEFAULT_PROMPTS[5].content, max_tokens=96, measured=True),
    ]


def build_server_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env.pop("OMLX_STEER_PROFILES", None)
    env.update(ZERO_SHOT_ONLINE_ENV)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(":") if p]
    if str(REPO_ROOT) not in pp_parts:
        pp_parts.insert(0, str(REPO_ROOT))
    env["PYTHONPATH"] = ":".join(pp_parts)
    if extra_env:
        env.update(extra_env)
    return env


def build_serve_command(model_root: Path, tmp_dir: Path, host: str = "127.0.0.1", port: int = 18011) -> List[str]:
    return [
        str(OMLX_PYTHON), "-m", "luckyroute.omlx_accel_089", "serve",
        "--model-dir", str(model_root), "--host", host, "--port", str(port),
        "--base-path", str(tmp_dir / "base"), "--paged-ssd-cache-dir", str(tmp_dir / "ssd_cache"),
        "--memory-guard", "off", "--headless",
    ]


def write_model_settings_v4(tmp_dir: Path, model_id: str, resident_fraction: float = 0.48) -> Path:
    base_path = tmp_dir / "base"
    base_path.mkdir(parents=True, exist_ok=True)
    settings_path = base_path / "model_settings.json"
    payload = {
        "version": 4,
        "models": {
            model_id: {
                "moe_expert_offload_enabled": True,
                "moe_expert_offload_resident_fraction": resident_fraction,
                "mtp_enabled": True,
                "deepseek_v41_engram_ssd_offload": False,
                "is_pinned": True,
            }
        },
    }
    settings_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return settings_path


def extract_combined_text(response_json: Dict[str, Any]) -> str:
    choices = response_json.get("choices") or []
    if not choices:
        return ""
    msg = (choices[0] or {}).get("message") or {}
    return f"{msg.get('content') or ''}{msg.get('reasoning_content') or ''}"


def parse_log_metrics(log_delta: str) -> Dict[str, Optional[float]]:
    def _match_float(patterns: List[str]) -> Optional[float]:
        for pat in patterns:
            m = re.search(pat, log_delta, flags=re.IGNORECASE)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    continue
        return None
    return {
        "server_tok_s": _match_float([r"server_tok_s[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"([0-9]+(?:\.[0-9]+)?)\s*tok/s"]),
        "mtp_tok_per_cycle": _match_float([r"mtp_tok_per_cycle[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"tokens?/cycle[=:\s]+([0-9]+(?:\.[0-9]+)?)"]),
        "moe_hit_pct": _match_float([r"moe_hit_pct[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"hit[\s_]*rate[=:\s]+([0-9]+(?:\.[0-9]+)?)"]),
        "ssd_fetched_mb": _match_float([r"ssd_fetched_mb[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"ssd[\s_]*fetched[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*MB"]),
        "prefill_evictions": _match_float([r"prefill_evictions[=:\s]+([0-9]+(?:\.[0-9]+)?)"]),
        "ttft_ms": _match_float([r"ttft_ms[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"TTFT[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms"]),
    }



def read_swap_usage_mb() -> Optional[float]:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([MG])", proc.stdout, flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    return val * 1024.0 if unit == "G" else val


def _wait_for_server(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Server did not become ready within {timeout_s}s")


def _post_chat_completion(base_url: str, model_name: str, prompt: Round4Prompt, temperature: float = 0.0, seed: int = 42, timeout_s: float = 300.0) -> Dict[str, Any]:
    body = {"model": model_name, "messages": [{"role": "user", "content": prompt.content}], "max_tokens": prompt.max_tokens, "temperature": temperature, "seed": seed}
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    parsed["_elapsed_s"] = time.monotonic() - t0
    return parsed


def run_benchmark(profile: str, model_dir: Optional[Path] = None, host: str = "127.0.0.1", port: Optional[int] = None, output_path: Optional[Path] = None, dry_run: bool = False) -> Dict[str, Any]:
    cfg = DEFAULT_MODEL_CONFIGS[profile]
    resolved_model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    model_id = cfg["model_id"]
    model_path = resolved_model_dir / model_id
    resolved_port = port if port is not None else int(cfg["port"])
    resolved_output = output_path or cfg["output_path"]
    prompts = build_round4_prompts()
    env = build_server_env()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"luckyroute_r4_{profile}_"))
    cmd = build_serve_command(resolved_model_dir, tmp_dir, host=host, port=resolved_port)
    model_settings_payload = {
        "version": 4,
        "models": {
            model_id: {
                "moe_expert_offload_enabled": True,
                "moe_expert_offload_resident_fraction": cfg["resident_fraction"],
                "mtp_enabled": True,
                "deepseek_v41_engram_ssd_offload": False,
                "is_pinned": True,
            }
        },
    }
    manifest = {
        "profile": profile,
        "model_key": cfg["model_key"],
        "model_id": model_id,
        "model_dir": str(resolved_model_dir),
        "model_path": str(model_path),
        "exists": model_path.exists(),
        "model_settings": model_settings_payload,
        "host": host,
        "port": resolved_port,
        "temperature": 0.0,
        "seed": 42,
        "omlx_steer_profiles_set": "OMLX_STEER_PROFILES" in env,
        "command": cmd,
        "applied_env": {k: env[k] for k in sorted(ZERO_SHOT_ONLINE_ENV) if k in env},
        "prompts": [{"name": p.name, "max_tokens": p.max_tokens, "measured": p.measured} for p in prompts],
    }
    if dry_run:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"tag": cfg["tag"], "mode": "zero_shot_online", "dry_run": True, "timestamp": datetime.now(timezone.utc).isoformat(), "manifest": manifest, "results": []}
    base_url = f"http://{host}:{resolved_port}"
    log_path = tmp_dir / "server.log"
    proc: Optional[subprocess.Popen[str]] = None
    log_f = None
    results: List[Dict[str, Any]] = []
    swap_start_mb = read_swap_usage_mb()
    swap_end_mb: Optional[float] = None
    failed = False
    try:
        write_model_settings_v4(tmp_dir, model_id=model_id, resident_fraction=cfg["resident_fraction"])
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        _wait_for_server(base_url)
        model_name = model_id
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5.0) as resp:
            data_list = (json.loads(resp.read().decode("utf-8")).get("data") or [])
            available_ids = {item.get("id") for item in data_list if isinstance(item, dict)}
            if available_ids and model_id not in available_ids:
                raise RuntimeError(f"Requested model_id {model_id!r} not in /v1/models: {sorted(x for x in available_ids if x)}")
        last_log_offset = log_path.stat().st_size if log_path.is_file() else 0
        for prompt in prompts:
            resp_json = _post_chat_completion(base_url, model_name, prompt)
            cur_size = log_path.stat().st_size if log_path.is_file() else 0
            log_delta = ""
            if cur_size > last_log_offset:
                with log_path.open("r", encoding="utf-8", errors="replace") as lf:
                    lf.seek(last_log_offset)
                    log_delta = lf.read()
            last_log_offset = cur_size
            combined_text = extract_combined_text(resp_json)
            results.append({
                "name": prompt.name, "measured": prompt.measured, "max_tokens": prompt.max_tokens,
                "elapsed_s": resp_json.get("_elapsed_s"), "usage": resp_json.get("usage") or {},
                "sanity": {"char_len": len(combined_text), "non_empty": len(combined_text.strip()) > 0},
                "metrics": parse_log_metrics(log_delta),
            })
    except Exception:
        failed = True
        raise
    finally:
        swap_end_mb = read_swap_usage_mb()
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        if failed and log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            if tail:
                print("=== server.log (last 20 lines) ===", file=sys.stderr)
                print("\n".join(tail), file=sys.stderr)
            saved_log = resolved_output.parent / f"{cfg['tag']}.server.log"
            try:
                saved_log.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log_path, saved_log)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
    swap_delta_mb = (
        round(swap_end_mb - swap_start_mb, 2)
        if (swap_start_mb is not None and swap_end_mb is not None)
        else None
    )
    payload = {
        "tag": cfg["tag"],
        "mode": "zero_shot_online",
        "dry_run": False,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest,
        "swap_start_mb": swap_start_mb,
        "swap_end_mb": swap_end_mb,
        "swap_delta_mb": swap_delta_mb,
        "results": results,
    }
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clean Round-4 zero_shot_online benchmark runner")
    parser.add_argument("--model", choices=sorted(DEFAULT_MODEL_CONFIGS.keys()), default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    profiles = [args.model] if args.model else ["glm53", "nano95"]
    runs = [
        run_benchmark(p, args.model_dir, args.host, args.port if len(profiles) == 1 else None, args.output if len(profiles) == 1 else None, args.dry_run)
        for p in profiles
    ]
    output_obj: Any = runs[0] if len(profiles) == 1 else {"runs": runs}
    print(json.dumps(output_obj, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
