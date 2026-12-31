"""Multi-turn live coding agent benchmark for oMLX + LuckyRoute modes.

Reuses server-harness and metric helpers from scripts/bench_vnext_e2e.py without
duplicating process management, log parsing, or swap-telemetry logic.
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
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench_vnext_e2e import (
    FULL_STACK_V41_ENV,
    ModeExecutionPlan,
    ModelBenchSpec,
    DEFAULT_MODEL_DIR,
    parse_server_log_chunk,
    read_macos_swap_usage,
    safe_hot_init_k,
    sanitize_subprocess_env,
    stream_chat_completion,
    wait_server_ready,
)

CANONICAL_MODES: tuple[str, ...] = (
    "lossless_kernels_only",
    "uniform_penalty_baseline",
    "calibrated_luckyroute",
    "zero_shot_online",
    "elastic_k",
)

TURN_SPECS: tuple[tuple[int, str, str, int], ...] = (
    (1, "repo_architecture_map", "Map the repository architecture across omxl_plugin, elastic_topk, and bench_vnext_e2e.", 180),
    (2, "trace_prefill_sync_bug", "Trace the prefill synchronization bug and explain blocking assumptions.", 220),
    (3, "analyze_swap_cliff", "Analyze the unified-memory swap cliff under rising KV/expert pressure.", 220),
    (4, "review_elastic_k_invariants", "Review elastic_k kernel invariants for Fetch, Sub, and Drop actions.", 220),
    (5, "propose_minimal_patch", "Propose a minimal patch preserving exact routing contracts.", 240),
    (6, "write_unit_test_plan", "Draft a deterministic unit test plan covering edge cases and regressions.", 180),
    (7, "implement_pytest_assertions", "Implement focused pytest assertions for mode plans and growing turns.", 220),
    (8, "audit_thread_safety", "Audit shared state, log readers, and subprocess teardown for thread safety.", 200),
    (9, "compare_uniform_vs_sensitivity", "Compare uniform penalty routing against sensitivity-aware LuckyRoute profiles.", 220),
    (10, "check_memory_guard_cap_math", "Verify memory guard cap math and safe_hot_init_k bounds.", 180),
    (11, "draft_benchmark_command", "Draft a reproducible CLI invocation for live multi-turn evaluation.", 160),
    (12, "summarize_pr_changelog", "Summarize the PR changelog, evidence separation, and remaining risks.", 180),
)

SNIPPET_SOURCES: tuple[str, ...] = (
    "luckyroute/omlx_plugin.py",
    "luckyroute/elastic_topk.py",
    "scripts/bench_vnext_e2e.py",
)


@dataclass(frozen=True)
class TurnSpec:
    turn_index: int
    name: str
    instruction: str
    max_tokens: int


@dataclass(frozen=True)
class AgentSessionConfig:
    model_name: str = "DeepSeek-V4.1-Flash-1214"
    model_dir: str = DEFAULT_MODEL_DIR
    resident_fraction: float = 0.48
    hot_init_cap: int = 176
    async_hot_init: int = 0
    num_turns: int = 12
    temperature: float = 0.0


def _load_snippet_chunks(repo_root: Path = REPO_ROOT) -> List[str]:
    chunks: List[str] = []
    for rel in SNIPPET_SOURCES:
        path = repo_root / rel
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            for i in range(0, len(text), 2400):
                piece = text[i : i + 2400].strip()
                if piece:
                    chunks.append(f"[{rel}#{i // 2400}]\n{piece}")
    if not chunks:
        chunks = [f"[fallback#{i}] def helper_{i}(x): return x + {i}" for i in range(12)]
    return chunks

def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)

def build_turn_messages(
    history: Sequence[Dict[str, str]],
    turn: TurnSpec,
    snippet_chunks: Sequence[str],
) -> List[Dict[str, str]]:
    """Build a monotonically growing OpenAI-compatible messages list for one turn."""
    messages: List[Dict[str, str]] = [dict(m) for m in history]
    chunk = snippet_chunks[(turn.turn_index - 1) % len(snippet_chunks)]
    # Include cumulative context slices so multi-turn prompt tokens grow realistically.
    prior_slices = "\n".join(
        snippet_chunks[j % len(snippet_chunks)][:900]
        for j in range(max(0, turn.turn_index - 3), turn.turn_index)
    )
    content = (
        f"Turn {turn.turn_index}/12 ({turn.name}): {turn.instruction}\n"
        f"Context slices:\n{prior_slices}\n"
        f"Primary excerpt:\n{chunk}"
    )
    messages.append({"role": "user", "content": content})
    return messages

def build_12_turn_payloads(
    repo_root: Path = REPO_ROOT,
    assistant_replies: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Construct deterministic 12-turn growing payloads (without live assistant text)."""
    snippets = _load_snippet_chunks(repo_root)
    history: List[Dict[str, str]] = []
    payloads: List[Dict[str, Any]] = []
    for idx, (t_idx, name, instr, max_toks) in enumerate(TURN_SPECS):
        spec = TurnSpec(t_idx, name, instr, max_toks)
        msgs = build_turn_messages(history, spec, snippets)
        payloads.append({
            "turn": t_idx,
            "name": name,
            "max_tokens": max_toks,
            "messages": msgs,
            "estimated_prompt_tokens": sum(estimate_tokens(m["content"]) for m in msgs),
        })
        reply = (
            assistant_replies[idx]
            if assistant_replies and idx < len(assistant_replies)
            else f"[stub-reply-{t_idx}] Completed {name}."
        )
        history.append(msgs[-1])
        history.append({"role": "assistant", "content": reply})
    return payloads

def resolve_profiles_json(repo_root: Path = REPO_ROOT) -> str:
    """Verify uniform_d040 exists in profiles_v2.json, else fall back to profiles.json."""
    v2_path = repo_root / "artifacts" / "deepseek_v41_profiles_v2.json"
    v1_path = repo_root / "artifacts" / "deepseek_v41_profiles.json"
    for candidate in (v2_path, v1_path):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            profiles = data.get("profiles") if isinstance(data, dict) else None
            if isinstance(profiles, dict) and "uniform_d040" in profiles:
                return str(candidate.resolve())
            if candidate == v2_path and isinstance(data, dict) and "layer_sensitivity" in data:
                return str(candidate.resolve())
    return str(v2_path.resolve()) if v2_path.exists() else str(v1_path.resolve())

def build_multiturn_mode_plan(
    mode: str,
    config: Optional[AgentSessionConfig] = None,
    repo_root: Path = REPO_ROOT,
    kernels_repo: Optional[str] = None,
) -> ModeExecutionPlan:
    """Build exact ModeExecutionPlan for one of the 5 multi-turn benchmark modes."""
    cfg = config or AgentSessionConfig()
    hot_k = safe_hot_init_k(cfg.resident_fraction, cap=cfg.hot_init_cap)
    base_env: Dict[str, str] = {
        str(k): str(v) for k, v in FULL_STACK_V41_ENV.items()
    }
    base_env.update({
        "OMLX_V41_HOT_INIT_K": str(hot_k),
        "OMLX_V41_HOT_INIT_SYNC_K": str(min(160, hot_k)),
        "OMLX_V41_HOT_INIT_ASYNC": str(cfg.async_hot_init),
        "OMLX_V41_PREFETCH_DEPTH": "2",
    })
    profiles_json = resolve_profiles_json(repo_root)
    repo_abs = str(repo_root.resolve())

    if mode == "lossless_kernels_only":
        env = dict(base_env)
        env.update({
            "OMLX_HOTROUTE_PROFILE": "off",
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_HOTROUTE_ELASTIC_K": "0",
        })
        return ModeExecutionPlan(
            mode=mode,
            description="Full-stack oMLX engine with HotRoute OFF (lossless baseline)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "uniform_penalty_baseline":
        env = dict(base_env)
        env.update({
            "OMLX_HOTROUTE_REPO": repo_abs,
            "OMLX_HOTROUTE_PROFILE": "uniform_d040",
            "OMLX_HOTROUTE_PROFILES_JSON": profiles_json,
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_HOTROUTE_ELASTIC_K": "0",
        })
        return ModeExecutionPlan(
            mode=mode,
            description="Uniform penalty baseline (uniform_d040, zero Head 0 reallocation)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "calibrated_luckyroute":
        env = dict(base_env)
        env.update({
            "OMLX_HOTROUTE_REPO": repo_abs,
            "OMLX_HOTROUTE_PROFILE": "lucky_pareto_v4",
            "OMLX_HOTROUTE_PROFILES_JSON": profiles_json,
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_HOTROUTE_ELASTIC_K": "0",
        })
        return ModeExecutionPlan(
            mode=mode,
            description="Calibrated LuckyRoute Head 0 + Head 1 + Head 2 (lucky_pareto_v4)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "zero_shot_online":
        env = dict(base_env)
        env.update({
            "OMLX_HOTROUTE_REPO": repo_abs,
            "OMLX_HOTROUTE_PROFILE": "zero_shot_online",
            "OMLX_HOTROUTE_ENTROPY_GATE": "1",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
            "OMLX_HOTROUTE_ELASTIC_K": "0",
        })
        return ModeExecutionPlan(
            mode=mode,
            description="Zero-shot online LuckyRoute (no offline calibration)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "elastic_k":
        env = dict(base_env)
        env.update({
            "OMLX_HOTROUTE_REPO": repo_abs,
            "OMLX_HOTROUTE_PROFILE": "lucky_pareto_v4",
            "OMLX_HOTROUTE_PROFILES_JSON": profiles_json,
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_HOTROUTE_ELASTIC_K": "1",
        })
        return ModeExecutionPlan(
            mode=mode,
            description="3-action Elastic-K Metal kernel (Fetch/Sub/Drop)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    raise ValueError(f"Unknown mode: {mode!r} (expected one of {CANONICAL_MODES})")

def aggregate_session_summary(
    turn_results: Sequence[Dict[str, Any]],
    total_wall_s: float,
    swap_before: Dict[str, Any],
    swap_after: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate per-turn records into session-level metrics."""
    n = len(turn_results)
    total_comp = sum(int(r.get("completion_tokens", 0) or 0) for r in turn_results)
    peak_prompt = max((int(r.get("prompt_tokens", 0) or 0) for r in turn_results), default=0)
    ttfts = [float(r["ttft_ms"]) for r in turn_results if r.get("ttft_ms") is not None]
    decodes = [
        float(r.get("server_tok_s") if r.get("server_tok_s") is not None else r.get("client_decode_tps", 0.0))
        for r in turn_results
    ]
    mtps = [float(r["mtp_tok_per_cycle"]) for r in turn_results if r.get("mtp_tok_per_cycle") is not None]
    hits = [float(r["moe_hit_pct"]) for r in turn_results if r.get("moe_hit_pct") is not None]
    ssd_mb = sum(float(r.get("ssd_mb_read", 0.0) or 0.0) for r in turn_results)

    before_mb = swap_before.get("used_mb")
    after_mb = swap_after.get("used_mb")
    swap_delta_mb = (
        round(float(after_mb) - float(before_mb), 2)
        if (before_mb is not None and after_mb is not None)
        else None
    )
    wall = max(1e-6, float(total_wall_s))
    return {
        "turns": n,
        "total_session_wall_s": round(float(total_wall_s), 3),
        "total_completion_tokens": total_comp,
        "effective_session_tps": round(total_comp / wall, 2),
        "mean_decode_tps": round(sum(decodes) / n, 2) if n else 0.0,
        "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "mean_mtp_tok_per_cycle": round(sum(mtps) / len(mtps), 3) if mtps else 0.0,
        "mean_moe_hit_pct": round(sum(hits) / len(hits), 2) if hits else 0.0,
        "total_ssd_mb_read": round(ssd_mb, 4),
        "total_ssd_gb_read": round(ssd_mb / 1000.0, 4),
        "peak_prompt_tokens": peak_prompt,
        "swap_before_mb": before_mb,
        "swap_after_mb": after_mb,
        "swap_delta_mb": swap_delta_mb,
    }

def format_markdown_summary(results_by_mode: Dict[str, Dict[str, Any]]) -> str:
    headers = [
        "Mode", "Wall (s)", "Comp Tok", "Eff tok/s", "Dec tok/s",
        "TTFT (ms)", "t/cyc", "Hit %", "Logical GB", "Peak Prm", "Swap dMB",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for mode, payload in results_by_mode.items():
        s = payload.get("summary", {})
        swap_d = s.get("swap_delta_mb")
        turns = payload.get("turns") or []
        gb = (sum(float(t["ssd_mb_read"]) for t in turns) / 1000
              if turns and all(t.get("ssd_mb_read") is not None for t in turns)
              else s.get("total_ssd_gb_read", 0.0))
        lines.append(
            f"| `{mode}` | {s.get('total_session_wall_s', 0.0):.2f} | "
            f"{s.get('total_completion_tokens', 0)} | {s.get('effective_session_tps', 0.0):.2f} | "
            f"{s.get('mean_decode_tps', 0.0):.2f} | {s.get('mean_ttft_ms', 0.0):.1f} | "
            f"{s.get('mean_mtp_tok_per_cycle', 0.0):.2f} | {s.get('mean_moe_hit_pct', 0.0):.1f}% | "
            f"{gb:.4f} | {s.get('peak_prompt_tokens', 0)} | "
            f"{f'{swap_d:+.1f}' if isinstance(swap_d, (int, float)) else '-'} |"
        )
    return "\n".join(lines)

def _stream_messages_completion(
    port: int,
    model_name: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "seed": 42,
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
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
    except urllib.error.HTTPError as exc:
        body = exc.read(2048).decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
        raise RuntimeError(f"Chat completion HTTPError {exc.code}: {body}") from exc
    t_end = time.perf_counter()
    comp_toks = int(usage.get("completion_tokens") or len(chunks))
    prompt_toks = int(usage.get("prompt_tokens") or sum(estimate_tokens(m["content"]) for m in messages))
    gen_s = max(1e-6, t_end - (t_first or t0))
    decode_tps = (max(0, comp_toks - 1) / gen_s) if comp_toks > 1 else (comp_toks / max(1e-6, t_end - t0))
    return {
        "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 2),
        "total_s": round(t_end - t0, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "client_decode_tps": round(decode_tps, 2),
        "assistant_text": "".join(chunks),
    }

def run_mode_session(
    mode: str,
    config: AgentSessionConfig,
    python_bin: str,
    port: int,
    checkpoint_path: Path,
    kernels_repo: Optional[str] = None,
    startup_timeout_s: float = 180.0,
) -> Dict[str, Any]:
    plan = build_multiturn_mode_plan(mode, config=config, kernels_repo=kernels_repo)
    snippets = _load_snippet_chunks(REPO_ROOT)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", mode)
    with tempfile.TemporaryDirectory(prefix=f"omlx_mt_{safe_tag}_") as tmp:
        base_dir = Path(tmp) / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(tmp) / "server.log"
        model_settings = {
            "version": 4,
            "memory_guard_tier": "aggressive",
            "models": {
                config.model_name: {
                    "moe_expert_offload_enabled": True,
                    "moe_expert_offload_resident_fraction": float(config.resident_fraction),
                    "mtp_enabled": True,
                    "deepseek_v41_engram_ssd_offload": True,
                    "is_pinned": True,
                }
            },
        }
        (base_dir / "model_settings.json").write_text(json.dumps(model_settings, indent=2), encoding="utf-8")
        env = sanitize_subprocess_env(plan)
        swap_before = read_macos_swap_usage()
        cmd = [
            python_bin, "-m", "omlx.cli", "serve",
            "--model-dir", config.model_dir,
            "--host", "127.0.0.1", "--port", str(port),
            "--base-path", str(base_dir),
            "--paged-ssd-cache-dir", str(Path(tmp) / "ssd_kv"),
            "--log-level", "info",
        ]
        log_f = log_path.open("w+", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        history: List[Dict[str, str]] = []
        turn_results: List[Dict[str, Any]] = []
        t_session_start = time.perf_counter()
        try:
            wait_server_ready(port, proc, timeout_s=startup_timeout_s)
            time.sleep(2.0)
            for t_idx, name, instr, max_toks in TURN_SPECS[: config.num_turns]:
                spec = TurnSpec(t_idx, name, instr, max_toks)
                messages = build_turn_messages(history, spec, snippets)
                log_f.flush()
                pos = log_path.stat().st_size
                res = _stream_messages_completion(
                    port, config.model_name, messages, max_toks, temperature=config.temperature
                )
                time.sleep(0.3)
                log_f.flush()
                with log_path.open("r", encoding="utf-8", errors="ignore") as rf:
                    rf.seek(pos)
                    chunk = rf.read()
                res.update(parse_server_log_chunk(chunk))
                res["turn"] = t_idx
                res["name"] = name
                turn_results.append(res)
                history.append(messages[-1])
                history.append({"role": "assistant", "content": res.get("assistant_text", "")})
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()
            time.sleep(2.0)
            swap_after = read_macos_swap_usage()

    total_wall_s = time.perf_counter() - t_session_start
    summary = aggregate_session_summary(turn_results, total_wall_s, swap_before, swap_after)
    mode_record = {
        "mode": mode,
        "description": plan.description,
        "env_overrides": plan.env_overrides,
        "turns": turn_results,
        "summary": summary,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            existing = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    modes_map = existing.setdefault("modes", {})
    modes_map[mode] = mode_record
    checkpoint_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return mode_record

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="12-turn coding agent live benchmark for oMLX + LuckyRoute.")
    parser.add_argument("--modes", nargs="+", default=list(CANONICAL_MODES), choices=list(CANONICAL_MODES))
    parser.add_argument("--model-name", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--kernels-repo", default=os.environ.get("OMLX_KERNELS_REPO"))
    parser.add_argument("--port", type=int, default=18120)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--checkpoint", default="artifacts/bench_multiturn_agent_checkpoint.json")
    parser.add_argument("--dry-run", action="store_true", help="Build plans and 12-turn payloads without GPU/server.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = AgentSessionConfig(model_name=args.model_name, model_dir=args.model_dir)
    payloads = build_12_turn_payloads(REPO_ROOT)
    plans = {m: build_multiturn_mode_plan(m, config=cfg, kernels_repo=args.kernels_repo) for m in args.modes}

    if args.dry_run:
        print(f"DRY-RUN: {len(payloads)} turns, {len(plans)} modes, hot_init_k={safe_hot_init_k(cfg.resident_fraction, cap=cfg.hot_init_cap)}")
        print(f"Token growth: {payloads[0]['estimated_prompt_tokens']} -> {payloads[-1]['estimated_prompt_tokens']} est tokens")
        for m, p in plans.items():
            print(f"  - {m}: profile={p.env_overrides.get('OMLX_HOTROUTE_PROFILE')} elastic_k={p.env_overrides.get('OMLX_HOTROUTE_ELASTIC_K')}")
        return 0

    checkpoint_path = REPO_ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    results_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in args.modes:
        rec = run_mode_session(
            mode=mode,
            config=cfg,
            python_bin=args.python_bin,
            port=args.port,
            checkpoint_path=checkpoint_path,
            kernels_repo=args.kernels_repo,
        )
        results_by_mode[mode] = rec
    print("\n" + format_markdown_summary(results_by_mode))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
