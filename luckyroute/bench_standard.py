"""20-Task Standard Benchmark + 16k Long-Context Agent Eval via Live oMLX + DSpark MTP."""
from __future__ import annotations
import importlib.util, json, os, plistlib, re, signal, subprocess, time, urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

PLIST_PATH = Path(os.environ.get("OMLX_PLIST_PATH", str(Path.home() / ".omlx/local.omlx.serve.plist")))
SERVER_LOG = Path(os.environ.get("OMLX_SERVER_LOG", str(Path.home() / ".omlx/logs/server.log")))
REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
TELEMETRY_PY = Path(os.environ["OMLX_TELEMETRY_PY"]) if os.environ.get("OMLX_TELEMETRY_PY") else None
PORT = 18002

MTP_RE = re.compile(r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+accept=(\d+)/(\d+)\s+\(([\d.]+)%\)")
MOE_RE = re.compile(r"MoE offload:\s+request=(\S+)\s+hit_rate=([\d.]+)%\s+hits=(\d+)\s+misses=(\d+)\s+fetched=([\d.]+)\s+MB\s+prompt=(\d+)\s+output=(\d+)")
DONE_RE = re.compile(r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)")

PYTHON_TASKS: List[Dict[str, Any]] = [
    {"id": f"py_{i:02d}", "kind": "python", "prompt": f"def solve_{i}(): return {i}", "tests": f"assert solve_{i}() == {i}"}
    for i in range(1, 11)
]
MATH_TASKS: List[Dict[str, Any]] = [
    {"id": "math_01_server_rack", "kind": "math", "prompt": "6*8*192*0.75-384", "answer": 6528},
    {"id": "math_02_ssd_bandwidth", "kind": "math", "prompt": "(12*3+28*0.5)*18*5", "answer": 4500},
    {"id": "math_03_tokens_budget", "kind": "math", "prompt": "5*240/40+10*360/60+15*2", "answer": 120},
    {"id": "math_04_profit_split", "kind": "math", "prompt": "14400*3/8-300", "answer": 5100},
    {"id": "math_05_train_meeting", "kind": "math", "prompt": "80*4", "answer": 320},
]
JSON_TASKS: List[Dict[str, Any]] = [
    {"id": "json_01_search_logs", "kind": "json", "prompt": "search_logs", "check": lambda o: o.get("tool") == "search_logs" and o.get("args", {}).get("limit") == 25},
    {"id": "json_02_git_pr", "kind": "json", "prompt": "create_pr", "check": lambda o: o.get("tool") == "create_pr" and o.get("args", {}).get("draft") is True},
    {"id": "json_03_sql_query", "kind": "json", "prompt": "run_query", "check": lambda o: o.get("tool") == "run_query" and o.get("args", {}).get("read_only") is True},
    {"id": "json_04_k8s_scale", "kind": "json", "prompt": "scale_deployment", "check": lambda o: o.get("tool") == "scale_deployment" and o.get("args", {}).get("replicas") == 4},
    {"id": "json_05_multi_step", "kind": "json", "prompt": "plan", "check": lambda o: isinstance(o.get("plan"), list) and len(o["plan"]) == 2},
]
ALL_20_TASKS = PYTHON_TASKS + MATH_TASKS + JSON_TASKS

def build_16k_codebase_prefix() -> str:
    files = [REPO_ROOT / "luckyroute" / n for n in ("_dynamic_gates.py", "_online_router.py", "omlx_plugin.py", "metal_kernels.py", "_generalize_runner.py", "joint_allocator.py")]
    files.append(REPO_ROOT / "docs/LUCKYROUTE_METHODOLOGY_VNEXT.md")
    if TELEMETRY_PY is not None: files.append(TELEMETRY_PY)
    parts, total = ["Repository snapshot:\n"], 0
    for p in files:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace")
            parts.append(f"\n### {p.name}\n{txt}\n"); total += len(txt)
            if total >= 52000: break
    return "".join(parts)

def verify_task(task: Dict[str, Any], text: str) -> Tuple[bool, str]:
    k = task["kind"]
    if k == "python":
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S); ns: Dict[str, Any] = {}
        try:
            exec(m.group(1) if m else text, ns); exec(task["tests"], ns); return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
    if k == "math":
        m = re.search(r"ANSWER\s*:\s*\$?(-?\d[\d,]*)", text, re.I)
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        val = int(m.group(1).replace(",", "")) if m else (int(nums[-1]) if nums else None)
        return val == task["answer"], f"got={val} exp={task['answer']}"
    if k == "json":
        m = re.search(r"\{.*\}", text.strip(), re.S)
        if not m: return False, "no json"
        try:
            obj = json.loads(m.group(0)); ok = bool(task["check"](obj))
            return ok, "ok" if ok else f"mismatch: {obj}"
        except Exception as exc:
            return False, f"json err: {exc}"
    return False, "unknown"

def load_hw_probe():
    if TELEMETRY_PY is None: return None
    try:
        spec = importlib.util.spec_from_file_location("omlx_telemetry", str(TELEMETRY_PY))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        p = mod.AppleHardwareProbe(); p.sample(); return p
    except Exception:
        return None

def wait_ready(port: int, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200 and json.loads(r.read().decode()).get("data"): return True
        except Exception:
            pass
        time.sleep(2.0)
    return False

def chat_req(port: int, messages: List[Dict[str, str]], max_tokens: int = 448) -> Tuple[str, Dict[str, Any], float]:
    body = json.dumps({"model": "DeepSeek-V4.1-Flash-1214", "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = json.loads(resp.read().decode())
    return raw["choices"][0]["message"].get("content") or "", raw.get("usage", {}), time.perf_counter() - t0

def tail_server_log_since(offset: int) -> Tuple[str, int]:
    if not SERVER_LOG.exists(): return "", offset
    size = SERVER_LOG.stat().st_size
    if size < offset: offset = 0
    with SERVER_LOG.open("rb") as f:
        f.seek(offset); chunk = f.read().decode("utf-8", errors="replace"); return chunk, f.tell()

def parse_single_req_log(chunk: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ms := list(MTP_RE.finditer(chunk)):
        out["mtp_tok_per_cycle"] = float(ms[-1].group(5)); out["mtp_accept_pct"] = float(ms[-1].group(8))
    if moes := list(MOE_RE.finditer(chunk)):
        m = moes[-1]; out.update({"moe_hit_pct": float(m.group(2)), "moe_misses": int(m.group(4)), "ssd_mb": float(m.group(5)), "prompt_tok": int(m.group(6)), "output_tok": int(m.group(7))})
    if dones := list(DONE_RE.finditer(chunk)):
        out["server_tps"] = float(dones[-1].group(4))
    return out

def run_profile_suite(profile: str, pf_depth: int, long_prefix: str, probe) -> Dict[str, Any]:
    pl = plistlib.loads(PLIST_PATH.read_bytes())
    env = {**os.environ, **{k: str(v) for k, v in pl.get("EnvironmentVariables", {}).items()}, "OMLX_HOTROUTE_PROFILE": profile, "OMLX_V41_PREFETCH_DEPTH": str(pf_depth)}
    cmd: List[str] = []; skip = False
    for a in pl["ProgramArguments"]:
        if skip: skip = False; continue
        if a == "--port": skip = True; continue
        cmd.append(a)
    cmd.extend(["--port", str(PORT)])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    lf = (ARTIFACTS_DIR / f"std_omlx_{profile}.log").open("w", encoding="utf-8")
    log_off = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    task_records: List[Dict[str, Any]] = []; counts = {"python": [0, 0], "math": [0, 0], "json": [0, 0]}; lc_res: Dict[str, Any] = {}
    try:
        if not wait_ready(PORT): raise RuntimeError(f"omlx serve failed for {profile}")
        _, log_off = tail_server_log_since(log_off)
        chat_req(PORT, [{"role": "user", "content": "OK"}], max_tokens=8); _, log_off = tail_server_log_since(log_off)
        for t in ALL_20_TASKS:
            hw = probe.sample() if probe else {}
            txt, usage, wall_s = chat_req(PORT, [{"role": "user", "content": t["prompt"]}])
            chunk, log_off = tail_server_log_since(log_off); met = parse_single_req_log(chunk); ok, note = verify_task(t, txt)
            counts[t["kind"]][1] += 1; counts[t["kind"]][0] += int(ok)
            task_records.append({"id": t["id"], "kind": t["kind"], "passed": ok, "note": note, "wall_s": round(wall_s, 2), "completion_tokens": usage.get("completion_tokens", 0), "gpu_w": hw.get("gpu_watts"), **met})
        sys_msg = {"role": "system", "content": long_prefix}
        _, _, dt_prime = chat_req(PORT, [sys_msg, {"role": "user", "content": "Ack."}], max_tokens=32)
        prime_met = parse_single_req_log(tail_server_log_since(log_off)[0])
        _, u_lc, dt_lc = chat_req(PORT, [sys_msg, {"role": "user", "content": "Review."}], max_tokens=320)
        lc_met = parse_single_req_log(tail_server_log_since(log_off)[0])
        lc_res = {"prompt_tokens": u_lc.get("prompt_tokens", prime_met.get("prompt_tok", 0)), "completion_tokens": u_lc.get("completion_tokens", 0), "wall_s": round(dt_lc, 2), "prime_s": round(dt_prime, 2), **lc_met}
    finally:
        proc.send_signal(signal.SIGTERM)
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        lf.close()
    avg = lambda k: round(sum(r[k] for r in task_records if r.get(k)) / max(sum(1 for r in task_records if r.get(k)), 1), 2)
    return {"profile": profile, "prefetch_depth": pf_depth, "pass_total": f"{sum(r['passed'] for r in task_records)}/{len(ALL_20_TASKS)}",
            "pass_python": f"{counts['python'][0]}/{counts['python'][1]}", "pass_math": f"{counts['math'][0]}/{counts['math'][1]}", "pass_json": f"{counts['json'][0]}/{counts['json'][1]}",
            "mean_server_tps": avg("server_tps"), "mean_moe_hit_pct": avg("moe_hit_pct"), "mean_mtp_tok_per_cycle": avg("mtp_tok_per_cycle"), "mean_mtp_accept_pct": avg("mtp_accept_pct"),
            "total_ssd_gb_20tasks": round(sum(r.get("ssd_mb", 0.0) for r in task_records) / 1024.0, 2), "mean_gpu_w": avg("gpu_w") or None, "long_context_15k": lc_res, "tasks": task_records}

def main() -> None:
    t0 = time.perf_counter(); probe = load_hw_probe(); prefix = build_16k_codebase_prefix()
    results = {p: run_profile_suite(p, d, prefix, probe) for p, d in (("off", 1), ("taper_bal_red", 2), ("taper_fast_red", 2), ("taper_fast_bu_rp", 2))}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "standard_20task_15k_report.json").write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "total_sec": round(time.perf_counter() - t0, 1), "results": results}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
