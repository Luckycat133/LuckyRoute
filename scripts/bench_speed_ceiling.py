"""Speed-ceiling benchmark runner for oMLX 0.8.10rc1 / 0.8.9 / v41-fast."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench_r4_online_clean import (  # noqa: E402
    Round4Prompt,
    build_round4_prompts,
)

OMLX_PYTHON = Path("/opt/homebrew/opt/omlx/libexec/bin/python3")
OMLX_V41_FAST_DIR = Path(
    os.environ.get(
        "OMLX_V41_FAST_DIR",
        str(Path.home() / ".omlx" / "omlx-v41-fast"),
    )
)
OMLX_V41_FAST_LAUNCH = OMLX_V41_FAST_DIR / "launch.py"
OMLX_0810_RESOURCES = Path(
    os.environ.get(
        "OMLX_0810_APP_RESOURCES",
        "/Applications/oMLX.app/Contents/Resources",
    )
)
OMLX_0810_PYTHON = Path(
    os.environ.get(
        "OMLX_0810_PYTHON",
        str(OMLX_0810_RESOURCES / "Python/cpython-3.11/bin/python3.11"),
    )
)
OMLX_0810_PYTHONPATH = os.environ.get(
    "OMLX_0810_PYTHONPATH",
    f"{OMLX_0810_RESOURCES}:{OMLX_0810_RESOURCES / 'Python/framework-mlx-base/lib/python3.11/site-packages'}",
)
DEFAULT_MODEL_DIR = Path(os.environ.get("OMLX_MODEL_DIR", "/Volumes/Models/omlx-models"))

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "ds_v41_r48": {"model_id": "DeepSeek-V4.1-Flash-1214", "resident_fraction": 0.48},
    "glm53_r48": {"model_id": "Jundot-GLM-5.3-Flash-oQ4e-mtp", "resident_fraction": 0.48},
    "nano95_r48": {"model_id": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp", "resident_fraction": 0.48},
    "nano95_fullram": {"model_id": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp", "resident_fraction": 1.0},
    "qwen4_fullram": {"model_id": "Qwen4-35B-A3B-oQ4e-mtp", "resident_fraction": 1.0},
}


def parse_extra_env(pairs: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --extra-env entry (expected KEY=VAL): {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def build_child_env(
    runtime: str,
    profile: str,
    extra_env: Optional[Dict[str, str]] = None,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env = dict(base_env if base_env is not None else os.environ)
    env.pop("OMLX_STEER_PROFILES", None)
    env["OMLX_HOTROUTE_PROFILE"] = profile
    env["OMLX_HOTROUTE_REPO"] = str(REPO_ROOT)

    parts = [str(REPO_ROOT)]
    if runtime in ("omlx0810_stock", "omlx0810_accel"):
        parts.append(OMLX_0810_PYTHONPATH)
    elif runtime == "v41_fast":
        parts.append(str(OMLX_V41_FAST_DIR))
    existing = env.get("PYTHONPATH", "")
    for p in existing.split(":"):
        if p and p not in parts:
            parts.append(p)
    env["PYTHONPATH"] = ":".join(parts)

    if extra_env:
        env.update(extra_env)
    return env


def write_model_settings_v4(
    tmp_dir: Path,
    model_id: str,
    resident_fraction: float,
    engram_ssd_offload: bool = True,
    ane_prefill: bool = False,
) -> Path:
    base_path = tmp_dir / "base"
    base_path.mkdir(parents=True, exist_ok=True)
    settings_path = base_path / "model_settings.json"
    model_entry: Dict[str, Any] = {
        "moe_expert_offload_enabled": resident_fraction < 1.0,
        "moe_expert_offload_resident_fraction": resident_fraction,
        "mtp_enabled": True,
        "deepseek_v41_engram_ssd_offload": engram_ssd_offload,
        "is_pinned": True,
    }
    if ane_prefill:
        model_entry["qwen35_ane_prefill_enabled"] = True
    payload = {"version": 4, "models": {model_id: model_entry}}
    settings_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return settings_path


def build_serve_command(
    runtime: str,
    model_dir: Path,
    tmp_dir: Path,
    host: str = "127.0.0.1",
    port: int = 18099,
) -> List[str]:
    base_args = [
        "serve", "--model-dir", str(model_dir), "--host", host, "--port", str(port),
        "--base-path", str(tmp_dir / "base"), "--paged-ssd-cache-dir", str(tmp_dir / "ssd_cache"),
        "--memory-guard", "off", "--headless",
    ]
    if runtime == "omlx0810_stock":
        return [str(OMLX_0810_PYTHON), "-m", "omlx.cli", *base_args]
    if runtime == "omlx0810_accel":
        return [str(OMLX_0810_PYTHON), "-m", "luckyroute.omlx_accel_0810", *base_args]
    if runtime == "omlx089_accel":
        return [str(OMLX_PYTHON), "-m", "luckyroute.omlx_accel_089", *base_args]
    if runtime == "v41_fast":
        return [str(OMLX_PYTHON), str(OMLX_V41_FAST_LAUNCH), *base_args]
    raise ValueError(f"Unsupported runtime: {runtime}")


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

    mtp_cycle_match = re.search(
        r"(?:tokens|tok)/cycle=([0-9]+(?:\.[0-9]+)?).*?accept=\d+/\d+\s+\(([0-9]+(?:\.[0-9]+)?)%\).*?"
        r"timing\[backbone=([0-9]+(?:\.[0-9]+)?)ms\s+mtp=([0-9]+(?:\.[0-9]+)?)ms",
        log_delta,
        flags=re.IGNORECASE,
    )
    mtp_tok_per_cycle = (
        float(mtp_cycle_match.group(1))
        if mtp_cycle_match
        else _match_float([r"mtp_tok_per_cycle[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"tokens?/cycle[=:\s]+([0-9]+(?:\.[0-9]+)?)"])
    )
    mtp_accept_pct = (
        float(mtp_cycle_match.group(2))
        if mtp_cycle_match
        else _match_float([r"mtp_accept_pct[=:\s]+([0-9]+(?:\.[0-9]+)?)"])
    )
    backbone_ms = (
        float(mtp_cycle_match.group(3))
        if mtp_cycle_match
        else _match_float([r"backbone_ms[=:\s]+([0-9]+(?:\.[0-9]+)?)"])
    )
    mtp_head_ms = (
        float(mtp_cycle_match.group(4))
        if mtp_cycle_match
        else _match_float([r"mtp_head_ms[=:\s]+([0-9]+(?:\.[0-9]+)?)"])
    )

    moe_match = re.search(
        r"MoE offload:.*?hit_rate=([0-9]+(?:\.[0-9]+)?)%.*?fetched=([0-9]+(?:\.[0-9]+)?)\s*MB",
        log_delta,
        flags=re.IGNORECASE,
    )
    moe_hit_pct = (
        float(moe_match.group(1))
        if moe_match
        else _match_float([r"moe_hit_pct[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"hit[\s_]*rate[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*%?"])
    )
    ssd_fetched_mb = (
        float(moe_match.group(2))
        if moe_match
        else _match_float([r"ssd_fetched_mb[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"ssd[\s_]*fetched[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*MB"])
    )

    chat_match = re.search(
        r"Chat completion:.*?(\d+)\s+tokens\s+in\s+([0-9]+(?:\.[0-9]+)?)s\s+\(([0-9]+(?:\.[0-9]+)?)\s+tok/s\)",
        log_delta,
        flags=re.IGNORECASE,
    )
    server_tok_s = (
        float(chat_match.group(3))
        if chat_match
        else _match_float([r"server_tok_s[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"([0-9]+(?:\.[0-9]+)?)\s*tok/s"])
    )

    return {
        "server_tok_s": server_tok_s,
        "mtp_tok_per_cycle": mtp_tok_per_cycle,
        "mtp_accept_pct": mtp_accept_pct,
        "backbone_ms": backbone_ms,
        "mtp_head_ms": mtp_head_ms,
        "moe_hit_pct": moe_hit_pct,
        "ssd_fetched_mb": ssd_fetched_mb,
        "prefill_evictions": _match_float([r"prefill_evictions[=:\s]+([0-9]+(?:\.[0-9]+)?)"]),
        "ttft_ms": _match_float([r"ttft_ms[=:\s]+([0-9]+(?:\.[0-9]+)?)", r"TTFT[=:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms"]),
    }


def read_swap_usage_mb() -> Optional[float]:
    try:
        proc = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5, check=False)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([MG])", proc.stdout, flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return val * 1024.0 if m.group(2).upper() == "G" else val


def verify_model_loaded(models_payload: Dict[str, Any], expected_model_id: str) -> bool:
    data = models_payload.get("data", [])
    ids = [item.get("id") for item in data if isinstance(item, dict)]
    return expected_model_id in ids


def compute_summary(
    cold_rows: List[Dict[str, Any]],
    warm_rows: Optional[List[Dict[str, Any]]] = None,
    swap_start_mb: float = 0.0,
    swap_end_mb: float = 0.0,
) -> Dict[str, Any]:
    cold_measured = [r for r in cold_rows if r.get("measured", True)]
    cold_speeds = [float(r["server_tok_s"]) for r in cold_measured if r.get("server_tok_s") is not None]
    hits = [float(r["moe_hit_pct"]) for r in cold_measured if r.get("moe_hit_pct") is not None]
    ssd_mb = sum(float(r.get("ssd_fetched_mb") or 0.0) for r in cold_measured)
    mtps = [float(r["mtp_tok_per_cycle"]) for r in cold_measured if r.get("mtp_tok_per_cycle") is not None]
    all_sane = all(bool(r.get("non_empty")) and int(r.get("char_len", 0)) > 0 for r in cold_measured)

    summary: Dict[str, Any] = {
        "cold_measured_mean_tok_s": round(statistics.mean(cold_speeds), 3) if cold_speeds else 0.0,
        "warm_measured_mean_tok_s": None,
        "mean_hit_pct": round(statistics.mean(hits), 2) if hits else None,
        "total_ssd_mb": round(ssd_mb, 2),
        "mean_mtp_tpc": round(statistics.mean(mtps), 3) if mtps else None,
        "swap_delta_mb": round(float(swap_end_mb) - float(swap_start_mb), 2),
        "all_sane": all_sane,
    }
    if warm_rows:
        warm_measured = [r for r in warm_rows if r.get("measured", True)]
        warm_speeds = [float(r["server_tok_s"]) for r in warm_measured if r.get("server_tok_s") is not None]
        if warm_speeds:
            summary["warm_measured_mean_tok_s"] = round(statistics.mean(warm_speeds), 3)
        summary["all_sane"] = summary["all_sane"] and all(
            bool(r.get("non_empty")) and int(r.get("char_len", 0)) > 0 for r in warm_measured
        )
    return summary


def _wait_for_server(base_url: str, proc: Optional[subprocess.Popen[str]] = None, timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Server did not become ready within {timeout_s}s")


def _post_completion(port: int, model_id: str, prompt: Round4Prompt, log_path: Path, timeout: float = 420.0) -> Dict[str, Any]:
    offset_before = log_path.stat().st_size if log_path.exists() else 0
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt.content}],
        "max_tokens": prompt.max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = max(time.perf_counter() - t0, 1e-6)
    log_delta = ""
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(offset_before)
            log_delta = f.read()
    parsed_log = parse_log_metrics(log_delta)
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = f"{msg.get('content') or ''}{msg.get('reasoning_content') or ''}"
    usage = raw.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    wall_tok_s = completion_tokens / elapsed
    server_tok_s = parsed_log["server_tok_s"] if parsed_log["server_tok_s"] is not None else wall_tok_s
    row = {
        "name": prompt.name,
        "measured": prompt.measured,
        "server_tok_s": server_tok_s,
        "wall_tok_s": wall_tok_s,
        "ttft_ms": parsed_log["ttft_ms"],
        "mtp_tok_per_cycle": parsed_log["mtp_tok_per_cycle"],
        "mtp_accept_pct": parsed_log["mtp_accept_pct"],
        "backbone_ms": parsed_log["backbone_ms"],
        "mtp_head_ms": parsed_log["mtp_head_ms"],
        "moe_hit_pct": parsed_log["moe_hit_pct"],
        "ssd_fetched_mb": parsed_log["ssd_fetched_mb"],
        "prefill_evictions": parsed_log["prefill_evictions"],
        "char_len": len(content),
        "non_empty": bool(content.strip()),
        "preview": content[:120],
    }
    print(
        f"[{prompt.name}] server_tok_s={server_tok_s:.2f} wall_tok_s={wall_tok_s:.2f} "
        f"hit={row['moe_hit_pct']} ssd_mb={row['ssd_fetched_mb']} "
        f"mtp_tpc={row['mtp_tok_per_cycle']} bb_ms={row['backbone_ms']}",
        file=sys.stderr,
        flush=True,
    )
    return row


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark oMLX speed ceiling")
    parser.add_argument("--runtime", required=True, choices=["omlx0810_stock", "omlx0810_accel", "v41_fast", "omlx089_accel"])
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--profile", default="zero_shot_online")
    parser.add_argument("--extra-env", action="append", default=[])
    parser.add_argument("--port", type=int, default=18099)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--warm-repeat", type=int, default=0)
    parser.add_argument("--engram-resident", action="store_true", help="Keep DeepSeek-V4.1 Engram shards resident (disable SSD offload)")
    parser.add_argument("--ane-prefill", action="store_true", help="Enable qwen35_ane_prefill_enabled for Qwen4")
    parser.add_argument("--resident-fraction", type=float, default=None, help="Override resident fraction for model_settings.json")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    extra_env = parse_extra_env(args.extra_env)
    child_env = build_child_env(args.runtime, args.profile, extra_env=extra_env)
    spec = MODEL_SPECS[args.model]
    effective_rf = float(spec["resident_fraction"]) if args.resident_fraction is None else float(args.resident_fraction)
    prompts = build_round4_prompts()

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"luckyroute_speed_{args.model}_"))
    cmd = build_serve_command(args.runtime, args.model_dir, tmp_dir, port=args.port)

    if args.dry_run:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        plan = {
            "runtime": args.runtime,
            "model": args.model,
            "model_id": spec["model_id"],
            "resident_fraction": effective_rf,
            "profile": args.profile,
            "port": args.port,
            "warm_repeat": args.warm_repeat,
            "prompts": [p.name for p in prompts],
            "omlx_steer_profiles_stripped": "OMLX_STEER_PROFILES" not in child_env,
            "command": cmd,
        }
        print(json.dumps(plan, indent=2))
        return 0

    log_path = tmp_dir / "server.log"
    proc: Optional[subprocess.Popen[str]] = None
    log_f = None
    failed = False
    swap_start = read_swap_usage_mb() or 0.0
    try:
        write_model_settings_v4(
            tmp_dir,
            spec["model_id"],
            effective_rf,
            engram_ssd_offload=not args.engram_resident,
            ane_prefill=args.ane_prefill,
        )
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=child_env, stdout=log_f, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        _wait_for_server(f"http://127.0.0.1:{args.port}", proc=proc, timeout_s=240.0)
        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=5.0) as resp:
            models_payload = json.loads(resp.read().decode("utf-8"))
        if not verify_model_loaded(models_payload, spec["model_id"]):
            print(f"Expected model {spec['model_id']} not found in /v1/models", file=sys.stderr)
            return 2
        cold_rows = [_post_completion(args.port, spec["model_id"], p, log_path, timeout=420.0) for p in prompts]
        warm_rows: List[Dict[str, Any]] = []
        measured_prompts = [p for p in prompts if p.measured]
        for _ in range(max(0, args.warm_repeat)):
            for p in measured_prompts:
                warm_rows.append(_post_completion(args.port, spec["model_id"], p, log_path, timeout=420.0))
        swap_end = read_swap_usage_mb() or swap_start
        summary = compute_summary(cold_rows, warm_rows=warm_rows or None, swap_start_mb=swap_start, swap_end_mb=swap_end)
        payload = {
            "runtime": args.runtime,
            "model": args.model,
            "model_id": spec["model_id"],
            "resident_fraction": effective_rf,
            "profile": args.profile,
            "cold_rows": cold_rows,
            "warm_rows": warm_rows,
            "summary": summary,
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0
    except Exception:
        failed = True
        raise
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
        if log_f is not None:
            log_f.close()
        if failed and log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            if tail:
                print("=== server.log (last 40 lines) ===", file=sys.stderr)
                print("\n".join(tail), file=sys.stderr, flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
