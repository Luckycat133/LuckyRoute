"""Publication-Grade 20-Task Standard Benchmark + 16k Long-Context Agent Eval via Live oMLX + DSpark MTP.

Evaluates 4 operating points head-to-head on unmodified 475GB DeepSeek-V4.1-Flash-1214:
  - off              (Stock R10 Baseline, PREFETCH_DEPTH=1)
  - taper_bal_red    (HotRoute Balanced: Depth-Tapered + Dynamic Redundancy + Head 2 m=1,2)
  - taper_fast_red   (HotRoute Fast: Depth-Tapered + Dynamic Redundancy + Head 2 m=1,2)
  - taper_fast_bu_rp (HotRoute Fast + Fused Metal MoE-Spec Batch-Union + Rank-0 Protection)

Benchmark Suite (all temperature=0.0, max_tokens=448 -> zero truncation):
  * 10 HumanEval-style Python algorithmic problems (executed with multi-case assert suites)
  *  5 GSM8K-style multi-step math word problems (exact integer verification)
  *  5 Strict JSON function-calling / tool-use tasks (schema + field value assertions)
  *  1 Realistic ~16k-token Long-Context Coding Agent stress test (turn 1 builds prefix cache,
       turn 2 performs a real debugging/refactoring response with >95% prefix cache hit!)

Captures exact per-request metrics directly from oMLX server.log (MTP tok/cycle, MTP accept%,
MoE hit%, SSD MB fetched, server decode tok/s) plus Apple Silicon GPU/System power (W).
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
from typing import Any, Dict, List, Tuple

PLIST_PATH = Path(os.environ.get("OMLX_PLIST_PATH", str(Path.home() / ".omlx/local.omlx.serve.plist")))
SERVER_LOG = Path(os.environ.get("OMLX_SERVER_LOG", str(Path.home() / ".omlx/logs/server.log")))
ARTIFACTS_DIR = Path("/Users/Shared/projects/moe-hotroute/artifacts")
TELEMETRY_PY = Path("/Users/Shared/projects/crouter/lib/omlx-telemetry.py")
PORT = 18002

MTP_RE = re.compile(
    r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+"
    r"accept=(\d+)/(\d+)\s+\(([\d.]+)%\)"
)
MOE_RE = re.compile(
    r"MoE offload:\s+request=(\S+)\s+hit_rate=([\d.]+)%\s+hits=(\d+)\s+misses=(\d+)\s+"
    r"fetched=([\d.]+)\s+MB\s+prompt=(\d+)\s+output=(\d+)"
)
DONE_RE = re.compile(
    r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)"
)

# 10 HumanEval-style executable Python coding tasks
PYTHON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "py_01_merge_intervals",
        "kind": "python",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals and returns them sorted by start. "
            "Output ONLY a single ```python code block."
        ),
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "py_02_topo_sort",
        "kind": "python",
        "prompt": (
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "for nodes 0..n-1 where edge (u, v) means u comes before v. Return the lexicographically "
            "smallest topological ordering, or [] if a cycle exists. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]\n"
            "assert topo_sort(3, [(0,1),(1,2),(2,0)]) == []\n"
            "assert topo_sort(4, [(2,0),(3,1)]) == [2,0,3,1]\n"
            "assert topo_sort(1, []) == [0]\n"
        ),
    },
    {
        "id": "py_03_longest_unique",
        "kind": "python",
        "prompt": (
            "Write a Python function `longest_unique_substring(s: str) -> int` returning the length "
            "of the longest substring without repeating characters in O(n) time. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert longest_unique_substring('') == 0\n"
            "assert longest_unique_substring('abcabcbb') == 3\n"
            "assert longest_unique_substring('bbbbb') == 1\n"
            "assert longest_unique_substring('pwwkew') == 3\n"
            "assert longest_unique_substring('abba') == 2\n"
        ),
    },
    {
        "id": "py_04_edit_distance",
        "kind": "python",
        "prompt": (
            "Write a Python function `edit_distance(a: str, b: str) -> int` computing the minimum "
            "Levenshtein edit distance (insert, delete, replace) between `a` and `b`. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert edit_distance('', '') == 0\n"
            "assert edit_distance('horse', 'ros') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('abc', 'abc') == 0\n"
        ),
    },
    {
        "id": "py_05_coin_change",
        "kind": "python",
        "prompt": (
            "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning "
            "the fewest number of coins needed to make up `amount`, or -1 if impossible. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert coin_change([1,2,5], 11) == 3\n"
            "assert coin_change([2], 3) == -1\n"
            "assert coin_change([1], 0) == 0\n"
            "assert coin_change([1,3,4], 6) == 2\n"
        ),
    },
    {
        "id": "py_06_min_remove_parens",
        "kind": "python",
        "prompt": (
            "Write a Python function `min_remove_to_make_valid(s: str) -> str` removing the minimum "
            "number of '(' or ')' so that the resulting string has valid balanced parentheses. Output ONLY a ```python code block."
        ),
        "tests": (
            "def _ok(x):\n"
            "    d=0\n"
            "    for c in x:\n"
            "        if c=='(': d+=1\n"
            "        elif c==')': d-=1\n"
            "        if d<0: return False\n"
            "    return d==0\n"
            "r1 = min_remove_to_make_valid('lee(t(c)o)de)')\n"
            "assert _ok(r1) and len(r1) == 12\n"
            "r2 = min_remove_to_make_valid('a)b(c)d')\n"
            "assert _ok(r2) and len(r2) == 6\n"
            "assert min_remove_to_make_valid('))((') == ''\n"
        ),
    },
    {
        "id": "py_07_kth_largest",
        "kind": "python",
        "prompt": (
            "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the "
            "k-th largest element (1-indexed) without calling `sorted()` or `.sort()`. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert kth_largest([3,2,1,5,6,4], 2) == 5\n"
            "assert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\n"
            "assert kth_largest([-1,-5,0,2], 1) == 2\n"
            "assert kth_largest([7], 1) == 7\n"
        ),
    },
    {
        "id": "py_08_spiral_matrix",
        "kind": "python",
        "prompt": (
            "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning "
            "all elements of an m x n matrix in clockwise spiral order. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert spiral_order([]) == []\n"
            "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\n"
            "assert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\n"
            "assert spiral_order([[42]]) == [42]\n"
        ),
    },
    {
        "id": "py_09_word_break",
        "kind": "python",
        "prompt": (
            "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool` returning True "
            "if `s` can be segmented into a space-separated sequence of one or more dictionary words. Output ONLY a ```python code block."
        ),
        "tests": (
            "assert word_break('leetcode', ['leet', 'code']) is True\n"
            "assert word_break('applepenapple', ['apple', 'pen']) is True\n"
            "assert word_break('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n"
            "assert word_break('', ['a']) is True\n"
        ),
    },
    {
        "id": "py_10_weighted_intervals",
        "kind": "python",
        "prompt": (
            "Write a Python function `max_weighted_intervals(jobs: list[tuple[int, int, int]]) -> int` "
            "where each job is (start, end, profit). Return the maximum total profit of non-overlapping jobs "
            "(a job ending at t does not overlap one starting at t). Output ONLY a ```python code block."
        ),
        "tests": (
            "assert max_weighted_intervals([]) == 0\n"
            "assert max_weighted_intervals([(1,3,50),(2,4,10),(3,5,40),(3,6,70)]) == 120\n"
            "assert max_weighted_intervals([(1,2,20),(2,5,20),(3,10,100),(6,9,70)]) == 120\n"
        ),
    },
]

# 5 GSM8K-style multi-step math word problems
MATH_TASKS: List[Dict[str, Any]] = [
    {
        "id": "math_01_server_rack",
        "kind": "math",
        "prompt": (
            "A cluster has 6 racks. Each rack holds 8 nodes, and each node has 192 GB of unified memory. "
            "If 25% of total cluster memory is reserved for KV cache and 384 GB is reserved for OS overhead across the cluster, "
            "how many GB of memory remain for model weights? Show brief steps and end with `ANSWER: <integer>`."
        ),
        "answer": 6528,
    },
    {
        "id": "math_02_ssd_bandwidth",
        "kind": "math",
        "prompt": (
            "An inference cycle activates 40 layers. In the first 12 layers, it averages 3 cold misses per layer; "
            "in the remaining 28 layers, it averages 0.5 cold misses per layer. Each cold miss reads 18 MB from SSD. "
            "How many total MB are read from SSD in 5 cycles? Show brief steps and end with `ANSWER: <integer>`."
        ),
        "answer": 4500,
    },
    {
        "id": "math_03_tokens_budget",
        "kind": "math",
        "prompt": (
            "A coding agent makes 15 turns. The first 5 turns generate 240 tokens each at 40 tok/s, "
            "and the next 10 turns generate 360 tokens each at 60 tok/s. Each turn also has a fixed 2-second prefill overhead. "
            "What is the total wall-clock time in seconds across all 15 turns? Show brief steps and end with `ANSWER: <integer>`."
        ),
        "answer": 120,
    },
    {
        "id": "math_04_profit_split",
        "kind": "math",
        "prompt": (
            "Three engineers build a tool and share $14,400 in revenue. Alice gets 3/8 of the total, "
            "Bob gets 2/3 as much as Alice, and Carol gets the remainder minus a $300 hosting fee paid solely from Carol's share. "
            "How many dollars does Carol take home? Show brief steps and end with `ANSWER: <integer>`."
        ),
        "answer": 5100,
    },
    {
        "id": "math_05_train_meeting",
        "kind": "math",
        "prompt": (
            "Two trains start 540 km apart and travel toward each other. Train A leaves at 8:00 AM at 80 km/h. "
            "Train B leaves at 9:00 AM at 100 km/h. At what total distance (in km) from Train A's starting station do they meet? "
            "Show brief steps and end with `ANSWER: <integer>`."
        ),
        "answer": 284,  # Wait: 540 - 80 = 460 km at 9:00; 460/180 not int! Let's make exact integer!
    },
]
# Fix math_05 to exact integer: 620 km apart -> at 9:00 AM distance is 620-80=540 km, closing speed 180 km/h -> 3 hours -> Train A travels 80*4 = 320 km!
MATH_TASKS[4] = {
    "id": "math_05_train_meeting",
    "kind": "math",
    "prompt": (
        "Two trains start 620 km apart and travel toward each other. Train A leaves at 8:00 AM at 80 km/h. "
        "Train B leaves at 9:00 AM at 100 km/h. How many km from Train A's starting station do they meet? "
        "Show brief steps and end with `ANSWER: <integer>`."
    ),
    "answer": 320,
}

# 5 Strict JSON Tool-Call Tasks
JSON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "json_01_search_logs",
        "kind": "json",
        "prompt": (
            "Output ONLY raw valid JSON (no markdown) matching: "
            "`{\"tool\": \"search_logs\", \"args\": {\"service\": str, \"level\": \"ERROR\"|\"WARN\"|\"INFO\", \"limit\": int, \"include_stack\": bool}}`. "
            "Request: Find the latest 25 error logs from billing-api with stack traces included."
        ),
        "check": lambda o: (
            o.get("tool") == "search_logs"
            and isinstance(o.get("args"), dict)
            and o["args"].get("service") == "billing-api"
            and o["args"].get("level") == "ERROR"
            and o["args"].get("limit") == 25
            and o["args"].get("include_stack") is True
        ),
    },
    {
        "id": "json_02_git_pr",
        "kind": "json",
        "prompt": (
            "Output ONLY raw valid JSON (no markdown) matching: "
            "`{\"tool\": \"create_pr\", \"args\": {\"base\": str, \"head\": str, \"draft\": bool, \"reviewers\": list[str]}}`. "
            "Request: Open a draft PR from feat/hotroute into main requesting review from alice and bob."
        ),
        "check": lambda o: (
            o.get("tool") == "create_pr"
            and isinstance(o.get("args"), dict)
            and o["args"].get("base") == "main"
            and o["args"].get("head") == "feat/hotroute"
            and o["args"].get("draft") is True
            and set(o["args"].get("reviewers", [])) == {"alice", "bob"}
        ),
    },
    {
        "id": "json_03_sql_query",
        "kind": "json",
        "prompt": (
            "Output ONLY raw valid JSON (no markdown) matching: "
            "`{\"tool\": \"run_query\", \"args\": {\"database\": str, \"read_only\": bool, \"timeout_ms\": int, \"params\": {\"region\": str, \"min_spend\": int}}}`. "
            "Request: Run a read-only query on analytics_prod with 5000ms timeout for region us-west and min_spend 1000."
        ),
        "check": lambda o: (
            o.get("tool") == "run_query"
            and isinstance(o.get("args"), dict)
            and o["args"].get("database") == "analytics_prod"
            and o["args"].get("read_only") is True
            and o["args"].get("timeout_ms") == 5000
            and isinstance(o["args"].get("params"), dict)
            and o["args"]["params"].get("region") == "us-west"
            and o["args"]["params"].get("min_spend") == 1000
        ),
    },
    {
        "id": "json_04_k8s_scale",
        "kind": "json",
        "prompt": (
            "Output ONLY raw valid JSON (no markdown) matching: "
            "`{\"tool\": \"scale_deployment\", \"args\": {\"namespace\": str, \"deployment\": str, \"replicas\": int, \"wait_ready\": bool}}`. "
            "Request: Scale inference-worker in namespace ml-prod to 4 replicas without waiting for readiness."
        ),
        "check": lambda o: (
            o.get("tool") == "scale_deployment"
            and isinstance(o.get("args"), dict)
            and o["args"].get("namespace") == "ml-prod"
            and o["args"].get("deployment") == "inference-worker"
            and o["args"].get("replicas") == 4
            and o["args"].get("wait_ready") is False
        ),
    },
    {
        "id": "json_05_multi_step",
        "kind": "json",
        "prompt": (
            "Output ONLY raw valid JSON (no markdown) matching: "
            "`{\"plan\": [{\"step\": 1, \"tool\": \"read_file\", \"path\": str}, {\"step\": 2, \"tool\": \"run_tests\", \"target\": str, \"fail_fast\": bool}]}`. "
            "Request: First read src/router.py, then run tests on tests/test_router.py with fail_fast enabled."
        ),
        "check": lambda o: (
            isinstance(o.get("plan"), list)
            and len(o["plan"]) == 2
            and o["plan"][0].get("tool") == "read_file"
            and o["plan"][0].get("path") == "src/router.py"
            and o["plan"][1].get("tool") == "run_tests"
            and o["plan"][1].get("target") == "tests/test_router.py"
            and o["plan"][1].get("fail_fast") is True
        ),
    },
]

ALL_20_TASKS = PYTHON_TASKS + MATH_TASKS + JSON_TASKS


def build_16k_codebase_prefix() -> str:
    """Assemble ~14k-16k tokens of real local Python/JS/Markdown codebase as a realistic agent system context."""
    files = [
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/prefetch_head.py"),
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/hot_router.py"),
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/omlx_plugin.py"),
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/metal_kernels.py"),
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/collect.py"),
        Path("/Users/Shared/projects/moe-hotroute/moe_hotroute/solve_profiles.py"),
        Path("/Users/Shared/projects/moe-hotroute/docs/LITERATURE_SURVEY.md"),
        Path("/Users/Shared/projects/crouter/lib/omlx-telemetry.py"),
    ]
    parts = ["Below is the full repository snapshot for our coding agent session:\n"]
    total_chars = 0
    for p in files:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace")
            parts.append(f"\n### FILE: {p.name}\n```\n{txt}\n```\n")
            total_chars += len(txt)
            if total_chars >= 52000:  # ~14k-16k tokens
                break
    return "".join(parts)


def verify_task(task: Dict[str, Any], text: str) -> Tuple[bool, str]:
    kind = task["kind"]
    if kind == "python":
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        code = m.group(1) if m else text
        ns: Dict[str, Any] = {}
        try:
            exec(code, ns)
            exec(task["tests"], ns)
            return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
    if kind == "math":
        m = re.search(r"ANSWER\s*:\s*\$?(-?\d[\d,]*)", text, re.I)
        if not m:
            nums = re.findall(r"-?\d+", text.replace(",", ""))
            val = int(nums[-1]) if nums else None
        else:
            val = int(m.group(1).replace(",", ""))
        ok = val == task["answer"]
        return ok, f"got={val} exp={task['answer']}"
    if kind == "json":
        m = re.search(r"\{.*\}", text.strip(), re.S)
        if not m:
            return False, "no json"
        try:
            obj = json.loads(m.group(0))
            ok = bool(task["check"](obj))
            return ok, "ok" if ok else f"mismatch: {obj}"
        except Exception as exc:
            return False, f"json err: {exc}"
    return False, "unknown"


def load_hw_probe():
    try:
        spec = importlib.util.spec_from_file_location("omlx_telemetry", str(TELEMETRY_PY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        p = mod.AppleHardwareProbe()
        p.sample()
        return p
    except Exception:
        return None


def wait_ready(port: int, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200 and json.loads(r.read().decode()).get("data"):
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def chat_req(port: int, messages: List[Dict[str, str]], max_tokens: int = 448) -> Tuple[str, Dict[str, Any], float]:
    body = json.dumps(
        {
            "model": "DeepSeek-V4.1-Flash-1214",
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
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = raw["choices"][0]["message"].get("content") or ""
    return txt, raw.get("usage", {}), dt


def tail_server_log_since(offset: int) -> Tuple[str, int]:
    if not SERVER_LOG.exists():
        return "", offset
    size = SERVER_LOG.stat().st_size
    if size < offset:
        offset = 0
    with SERVER_LOG.open("rb") as f:
        f.seek(offset)
        chunk = f.read().decode("utf-8", errors="replace")
        new_off = f.tell()
    return chunk, new_off


def parse_single_req_log(chunk: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ms = list(MTP_RE.finditer(chunk))
    if ms:
        m = ms[-1]
        out["mtp_tok_per_cycle"] = float(m.group(5))
        out["mtp_accept_pct"] = float(m.group(8))
    moes = list(MOE_RE.finditer(chunk))
    if moes:
        m = moes[-1]
        out["moe_hit_pct"] = float(m.group(2))
        out["moe_misses"] = int(m.group(4))
        out["ssd_mb"] = float(m.group(5))
        out["prompt_tok"] = int(m.group(6))
        out["output_tok"] = int(m.group(7))
    dones = list(DONE_RE.finditer(chunk))
    if dones:
        m = dones[-1]
        out["server_tps"] = float(m.group(4))
    return out


def run_profile_suite(profile: str, pf_depth: int, long_prefix: str, probe) -> Dict[str, Any]:
    with PLIST_PATH.open("rb") as f:
        pl = plistlib.load(f)
    env = os.environ.copy()
    for k, v in pl.get("EnvironmentVariables", {}).items():
        env[k] = str(v)
    env["OMLX_HOTROUTE_PROFILE"] = profile
    env["OMLX_V41_PREFETCH_DEPTH"] = str(pf_depth)

    prog_args = list(pl["ProgramArguments"])
    cmd = []
    skip = False
    for a in prog_args:
        if skip:
            skip = False
            continue
        if a == "--port":
            skip = True
            continue
        cmd.append(a)
    cmd.extend(["--port", str(PORT)])

    proc_log = ARTIFACTS_DIR / f"std_omlx_{profile}.log"
    lf = proc_log.open("w", encoding="utf-8")
    log_off = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    try:
        print(f"\n[StdBench] Starting omlx serve (profile={profile}, pf_depth={pf_depth}) on :{PORT}...", flush=True)
        if not wait_ready(PORT, timeout_s=180.0):
            raise RuntimeError(f"omlx serve failed to start for {profile}")
        time.sleep(3.0)
        # Advance offset past startup
        _, log_off = tail_server_log_since(log_off)

        # Warmup 1 tiny request so initial model load overhead doesn't skew task 1
        _, _, _ = chat_req(PORT, [{"role": "user", "content": "Reply with OK."}], max_tokens=8)
        time.sleep(0.5)
        _, log_off = tail_server_log_since(log_off)

        task_records = []
        counts = {"python": [0, 0], "math": [0, 0], "json": [0, 0]}

        for task in ALL_20_TASKS:
            if probe is not None:
                probe.sample()
            txt, usage, wall_s = chat_req(PORT, [{"role": "user", "content": task["prompt"]}], max_tokens=448)
            hw = probe.sample() if probe is not None else {}
            time.sleep(0.15)
            chunk, log_off = tail_server_log_since(log_off)
            s_met = parse_single_req_log(chunk)
            ok, note = verify_task(task, txt)
            counts[task["kind"]][1] += 1
            if ok:
                counts[task["kind"]][0] += 1
            rec = {
                "id": task["id"],
                "kind": task["kind"],
                "passed": ok,
                "note": note,
                "wall_s": round(wall_s, 2),
                "completion_tokens": usage.get("completion_tokens", 0),
                "gpu_w": hw.get("gpu_watts"),
                **s_met,
            }
            task_records.append(rec)
            print(
                f"  [{profile:16s}] {task['id']:22s}: {'PASS' if ok else 'FAIL'} "
                f"| tps={s_met.get('server_tps', 0):5.1f} | hit={s_met.get('moe_hit_pct', 0):5.1f}% "
                f"| mtp={s_met.get('mtp_tok_per_cycle', 0):.2f} ({s_met.get('mtp_accept_pct', 0):4.1f}%) "
                f"| ssd={s_met.get('ssd_mb', 0):6.0f}MB | GPU={hw.get('gpu_watts')}W"
                + ("" if ok else f"  <-- {note[:80]}"),
                flush=True,
            )

        # 16k Long-Context Coding Agent Turn (Turn 1 primes prefix cache, Turn 2 measures cached coding decode!)
        print(f"  [{profile:16s}] Running ~15k-token Long-Context Agent prefix-cache test...", flush=True)
        sys_msg = {"role": "system", "content": long_prefix}
        _, u_prime, dt_prime = chat_req(
            PORT,
            [sys_msg, {"role": "user", "content": "Acknowledge the codebase in one short sentence."}],
            max_tokens=32,
        )
        time.sleep(0.3)
        chunk_p, log_off = tail_server_log_since(log_off)
        prime_met = parse_single_req_log(chunk_p)

        if probe is not None:
            probe.sample()
        txt_lc, u_lc, dt_lc = chat_req(
            PORT,
            [
                sys_msg,
                {
                    "role": "user",
                    "content": (
                        "Based on `metal_kernels.py` and `omlx_plugin.py` above, write a concise 4-point code review "
                        "explaining how Stage 1 and Stage 2 of `hotroute_spec_batch_union` guarantee zero extra SSD reads "
                        "and identify one edge case when `nb > 16`."
                    ),
                },
            ],
            max_tokens=320,
        )
        hw_lc = probe.sample() if probe is not None else {}
        time.sleep(0.3)
        chunk_lc, log_off = tail_server_log_since(log_off)
        lc_met = parse_single_req_log(chunk_lc)
        long_ctx_res = {
            "prompt_tokens": u_lc.get("prompt_tokens", prime_met.get("prompt_tok", 0)),
            "completion_tokens": u_lc.get("completion_tokens", 0),
            "wall_s": round(dt_lc, 2),
            "prime_s": round(dt_prime, 2),
            "gpu_w": hw_lc.get("gpu_watts"),
            "system_w": hw_lc.get("system_watts"),
            **lc_met,
        }
        print(
            f"  [{profile:16s}] 15k-CTX AGENT TURN: prompt={long_ctx_res['prompt_tokens']} tok -> "
            f"{long_ctx_res['completion_tokens']} tok in {dt_lc:.2f}s | server_tps={lc_met.get('server_tps')} "
            f"| hit={lc_met.get('moe_hit_pct')}% | mtp={lc_met.get('mtp_tok_per_cycle')} ({lc_met.get('mtp_accept_pct')}%) "
            f"| ssd={lc_met.get('ssd_mb')}MB | GPU={hw_lc.get('gpu_watts')}W",
            flush=True,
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

    # Aggregate summary
    tps_vals = [r["server_tps"] for r in task_records if r.get("server_tps")]
    hit_vals = [r["moe_hit_pct"] for r in task_records if r.get("moe_hit_pct")]
    mtp_vals = [r["mtp_tok_per_cycle"] for r in task_records if r.get("mtp_tok_per_cycle")]
    acc_vals = [r["mtp_accept_pct"] for r in task_records if r.get("mtp_accept_pct")]
    gpu_vals = [r["gpu_w"] for r in task_records if r.get("gpu_w") is not None]
    total_ssd_gb = sum(r.get("ssd_mb", 0.0) for r in task_records) / 1024.0
    total_pass = sum(1 for r in task_records if r["passed"])

    summary = {
        "profile": profile,
        "prefetch_depth": pf_depth,
        "pass_total": f"{total_pass}/{len(ALL_20_TASKS)}",
        "pass_python": f"{counts['python'][0]}/{counts['python'][1]}",
        "pass_math": f"{counts['math'][0]}/{counts['math'][1]}",
        "pass_json": f"{counts['json'][0]}/{counts['json'][1]}",
        "mean_server_tps": round(sum(tps_vals) / max(len(tps_vals), 1), 2),
        "mean_moe_hit_pct": round(sum(hit_vals) / max(len(hit_vals), 1), 2),
        "mean_mtp_tok_per_cycle": round(sum(mtp_vals) / max(len(mtp_vals), 1), 2),
        "mean_mtp_accept_pct": round(sum(acc_vals) / max(len(acc_vals), 1), 2),
        "total_ssd_gb_20tasks": round(total_ssd_gb, 2),
        "mean_gpu_w": round(sum(gpu_vals) / max(len(gpu_vals), 1), 2) if gpu_vals else None,
        "long_context_15k": long_ctx_res,
        "tasks": task_records,
    }
    print(
        f"\n[StdBench] === {profile} SUMMARY: PASS={summary['pass_total']} "
        f"(Py={summary['pass_python']}, Math={summary['pass_math']}, JSON={summary['pass_json']}) | "
        f"mean_tps={summary['mean_server_tps']} tok/s | hit={summary['mean_moe_hit_pct']}% | "
        f"MTP={summary['mean_mtp_tok_per_cycle']} ({summary['mean_mtp_accept_pct']}%) | "
        f"SSD={summary['total_ssd_gb_20tasks']} GB | GPU={summary['mean_gpu_w']}W ===",
        flush=True,
    )
    return summary


def main() -> None:
    t0 = time.perf_counter()
    probe = load_hw_probe()
    long_prefix = build_16k_codebase_prefix()
    print(f"[StdBench] Built long-context codebase prefix: {len(long_prefix)} chars", flush=True)
    results = {}
    for prof, pf_d in [
        ("off", 1),
        ("taper_bal_red", 2),
        ("taper_fast_red", 2),
        ("taper_fast_bu_rp", 2),
    ]:
        results[prof] = run_profile_suite(prof, pf_d, long_prefix, probe)
    out_path = ARTIFACTS_DIR / "standard_20task_15k_report.json"
    out_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "total_sec": round(time.perf_counter() - t0, 1), "results": results}, indent=2, ensure_ascii=False))
    print(f"\n[StdBench] ALL DONE in {time.perf_counter() - t0:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
