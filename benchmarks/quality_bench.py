"""QualityBench uses the quiet runner for full-model evaluation.

Programming tasks require the isolated macOS worker. MBPP+ uses the example assertions.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
import time
import urllib.request
from pathlib import Path
import importlib.util
from typing import Any, Dict, List, Optional, Sequence, Tuple

if importlib.util.find_spec("datasets") is not None:
    from datasets import load_dataset
else:  # pragma: no cover - optional dependency for stats-only imports
    load_dataset = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.quality_adapter import exec_humaneval_sandbox, exec_mbpp_sandbox
from benchmarks import code_judge, extended_judge
from benchmarks.harness_common import (
    BENCH_OUT_DIR,
    EXPERIMENTS,
    PristineServerSession,
    collect_repro_manifest,
    load_hw_probe,
    parse_omlx_request_chunk,
    read_swap_used_mb,
)

PORT = 18010


def wilson_ci95(passed: int, total: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval (percentage) for binary benchmark accuracy."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = passed / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * ((p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5)
    return (round(max(0.0, (center - half) * 100.0), 2), round(min(100.0, (center + half) * 100.0), 2))


def mcnemar_exact_p(base_outcomes: List[bool], cand_outcomes: List[bool]) -> float:
    """Two-sided exact binomial McNemar p-value on paired item-level pass/fail outcomes."""
    import math
    if len(base_outcomes) != len(cand_outcomes):
        raise ValueError("base_outcomes and cand_outcomes must have the same length")
    n01 = sum(1 for b, c in zip(base_outcomes, cand_outcomes) if (not b) and c)
    n10 = sum(1 for b, c in zip(base_outcomes, cand_outcomes) if b and (not c))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (1 << (n - 1))
    return min(1.0, p)


def openai_chat(
    port: int,
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1536,
    timeout: Optional[float] = 360.0,
) -> Tuple[str, Dict[str, Any], float, str]:
    body = json.dumps(
        {
            "model": model_id,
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
    effective_timeout = None if (timeout is not None and timeout <= 0) else timeout
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=effective_timeout) as r:
        raw = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = raw["choices"][0]
    msg = choice["message"]
    txt = msg.get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    # Strip any inline <think>...</think> chain-of-thought when scoring final answer
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    elif not txt and msg.get("reasoning_content"):
        txt = str(msg.get("reasoning_content") or "")
    return txt, raw.get("usage", {}), dt, finish_reason


def extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def parse_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_str)
    return m.group(1).replace(",", "").strip() if m else ""


def parse_gsm8k_pred(text: str) -> str:
    m = re.search(r"(?:####|ANSWER\s*:)\s*\$?([-+]?[\d,\.]+)", text, re.I)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def extract_last_boxed(text: str) -> str:
    r"""Extract the last \boxed{...} or \fbox{...} content, or fallback final answer."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\b", text))
    if matches:
        m = matches[-1]
        i = m.end()
        n = len(text)
        while i < n and text[i] in " \t\r":
            i += 1
        if i < n and text[i] == "{":
            depth = 0
            start = i + 1
            for j in range(i, n):
                ch = text[j]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start:j].strip()
            return ""
        return ""

    matches = list(re.finditer(r"(?:####|final answer[ 	]*(?:is)?[ 	]*:?)[ 	]*([^\n]*)", text, re.I))
    if not matches:
        return ""
    return matches[-1].group(1).strip().strip("$").rstrip(".")


def _norm_math_expr(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.strip("$").rstrip(".")
    return s



def _try_eval_math_float(s: str) -> float | None:
    """Safely evaluate a normalized math expression string to a finite float."""
    if not isinstance(s, str) or len(s) > 512:
        return None
    import ast
    import math

    expr = _norm_math_expr(s)
    if not expr or "_" in expr or "%" in expr or "$" in expr:
        return None
    for _ in range(4):
        nxt = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", expr)
        nxt = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", nxt)
        if nxt == expr:
            break
        expr = nxt
    expr = expr.replace("\\pi", "pi").replace("^", "**")
    expr = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)", lambda m: m.group(1).replace(",", ""), expr)
    if "," in expr or re.search(r"[^0-9.+\-*/()eEa-zA-Z]", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError, ValueError):
        return None
    nodes = 0

    def _eval(node: ast.AST) -> float:
        nonlocal nodes
        nodes += 1
        if nodes > 100:
            raise ValueError("node limit")
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            if isinstance(node.value, (int, float)):
                val = float(node.value)
                if math.isfinite(val):
                    return val
            raise ValueError("bad constant")
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                res = left + right
            elif isinstance(node.op, ast.Sub):
                res = left - right
            elif isinstance(node.op, ast.Mult):
                res = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0.0:
                    raise ZeroDivisionError
                res = left / right
            elif isinstance(node.op, ast.Pow):
                res = math.pow(left, right)
            else:
                raise ValueError("bad op")
            if not math.isfinite(res):
                raise ValueError("nonfinite")
            return res
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt":
            if len(node.args) != 1 or node.keywords:
                raise ValueError("bad sqrt")
            val = _eval(node.args[0])
            if val < 0.0:
                raise ValueError("neg sqrt")
            res = math.sqrt(val)
            if not math.isfinite(res):
                raise ValueError("nonfinite")
            return res
        raise ValueError("disallowed")

    try:
        out = _eval(tree)
    except (ValueError, ArithmeticError, RecursionError):
        return None
    return out if math.isfinite(out) else None


def grade_math500(pred_text: str, gold_answer: str) -> Tuple[bool, str]:
    pred_raw = extract_last_boxed(pred_text)
    np_ = _norm_math_expr(pred_raw)
    ng_ = _norm_math_expr(gold_answer)
    if not np_:
        return False, pred_raw
    if np_ == ng_:
        return True, pred_raw
    fp = _try_eval_math_float(pred_raw)
    fg = _try_eval_math_float(gold_answer)
    if fp is not None and fg is not None:
        tol = 1e-4 * max(1.0, abs(fg))
        if abs(fp - fg) <= tol:
            return True, pred_raw
    return False, pred_raw


def select_stratified_math500(ds: Any, limit: int) -> List[Dict[str, Any]]:
    """Deterministically select `limit` problems stratified evenly across MATH Levels 1..5."""
    if limit <= 0 or limit >= len(ds):
        return [dict(ds[i]) for i in range(len(ds))]
    by_level: Dict[int, List[Dict[str, Any]]] = {lv: [] for lv in (1, 2, 3, 4, 5)}
    for i in range(len(ds)):
        row = dict(ds[i])
        lv = int(row.get("level", 3))
        by_level.setdefault(lv, []).append(row)
    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for lv in (1, 2, 3, 4, 5):
            bucket = by_level.get(lv, [])
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _format_length_tag(target_tok: int) -> str:
    if target_tok >= 1_048_576 and target_tok % 1_048_576 == 0:
        return f"{target_tok // 1_048_576}m"
    return f"{target_tok // 1024}k"


def build_niah_cases(
    lengths: Sequence[int],
    depths: Sequence[float] = (0.55,),
) -> List[Dict[str, Any]]:
    filler = (
        "Distributed storage benchmarks show that sequential prefetch queues saturate NVMe channels "
        "when block alignment matches physical flash page boundaries across multi-die controllers. "
    )
    depth_list = list(depths) if depths else [0.55]
    cases: List[Dict[str, Any]] = []
    case_idx = 0
    for length_idx, target_tok in enumerate(lengths):
        target_chars = target_tok * 4
        reps = max(1, target_chars // len(filler))
        len_tag = _format_length_tag(target_tok)
        for depth in depth_list:
            clamped_depth = max(0.0, min(1.0, float(depth)))
            depth_pct = int(round(clamped_depth * 100))
            needle_code = f"ALPHA-{7319 + case_idx * 113 + length_idx * 997}"
            sector_id = case_idx + 1
            needle = f"\n[CONFIDENTIAL TELEMETRY KEY: The recovery passcode for Sector-{sector_id} is {needle_code}.]\n"
            mid = int(reps * clamped_depth)
            prefix = filler * mid
            suffix = filler * (reps - mid)
            haystack = f"{prefix}{needle}{suffix}"
            cases.append(
                {
                    "id": f"niah_{len_tag}_d{depth_pct:02d}",
                    "target_tokens": target_tok,
                    "depth": clamped_depth,
                    "needle_code": needle_code,
                    "needle_offset_chars": len(prefix),
                    "haystack_chars": len(haystack),
                    "prompt": (
                        f"{haystack}\n\nQuestion: What is the exact recovery passcode for Sector-{sector_id} "
                        f"mentioned in the text above? Reply with ONLY the passcode."
                    ),
                }
            )
            case_idx += 1
    return cases


def dry_run_check() -> None:
    print("[QualityBench] Dry-run verifying official datasets & sandbox execution...")
    he = load_dataset("openai/openai_humaneval", split="test")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    print(f"  HumanEval loaded: {len(he)} official problems (sample={he[0]['task_id']})")
    print(f"  GSM8K loaded    : {len(gsm)} official test problems (sample gold={parse_gsm8k_gold(gsm[0]['answer'])})")
    ok, msg = exec_humaneval_sandbox(he[0]["prompt"], he[0]["canonical_solution"], he[0]["test"], he[0]["entry_point"])
    assert ok, f"HumanEval canonical sandbox check failed: {msg}"
    print(f"  HumanEval canonical sandbox check: PASS ({msg})")
    niah = build_niah_cases([8192, 16384, 32768])
    print(f"  NIAH suite ready: {[c['id'] for c in niah]}")
    print(f"  Available pristine experiments ({len(EXPERIMENTS)}): {list(EXPERIMENTS.keys())}")
    print("[QualityBench] DRY-RUN OK! Environment is 100% ready (zero GPU used).")


def run_eval(
    config_ids: List[str],
    tasks: List[str],
    humaneval_limit: int,
    gsm8k_limit: int,
    math500_limit: int = 100,
    mbpp_limit: int = 100,
    max_tokens_code: int = 1536,
    max_tokens_math: int = 2048,
    out_tag: str = "",
    niah_lengths: Sequence[int] = (8192, 16384, 32768, 65536),
    niah_depths: Sequence[float] = (0.55,),
    model_dir: Optional[Path] = None,
    paged_ssd_cache_dir: Optional[Path] = None,
    out_prefix: str = "",
    port: int = PORT,
    timeout: float = 0.0,
) -> None:
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise RuntimeError("Full-model evaluation requires scripts/quiet_gpu_runner.sh")
    BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = load_hw_probe()  # noqa: F841
    he_ds = load_dataset("openai/openai_humaneval", split="test") if "humaneval" in tasks else None
    hep_ds = load_dataset("evalplus/humanevalplus", split="test") if "humaneval_plus" in tasks else None
    mbpp_ds = load_dataset("evalplus/mbppplus", split="test") if "mbpp_plus" in tasks else None
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test") if "gsm8k" in tasks else None
    math_rows = (
        select_stratified_math500(load_dataset("HuggingFaceH4/MATH-500", split="test"), math500_limit)
        if "math500" in tasks
        else []
    )
    niah_cases = build_niah_cases(niah_lengths, depths=niah_depths) if "niah" in tasks else []
    req_timeout: Optional[float] = None if timeout <= 0 else timeout

    all_reports: Dict[str, Any] = {}
    for cid in config_ids:
        exp = EXPERIMENTS[cid]
        manifest = collect_repro_manifest(exp)
        prefix = f"{out_prefix}_" if out_prefix else "quality_"
        log_path = BENCH_OUT_DIR / f"{prefix}{cid}.server.log"
        swap_before_mb = read_swap_used_mb()
        res: Dict[str, Any] = {"manifest": manifest, "scores": {}, "swap_before_mb": swap_before_mb}

        if "humaneval" in tasks or "mbpp_plus" in tasks:
            code_judge.preflight()
        if "humaneval_plus" in tasks:
            extended_judge.preflight()
        with PristineServerSession(
            exp,
            port,
            log_path,
            model_dir=model_dir,
            paged_ssd_cache_dir=paged_ssd_cache_dir,
        ) as sess:
            # Tiny warmup
            openai_chat(port, exp.model_id, [{"role": "user", "content": "OK"}], max_tokens=8, timeout=req_timeout)
            sess.tail_omlx_log()

            if he_ds is not None:
                n_he = min(len(he_ds), humaneval_limit) if humaneval_limit > 0 else len(he_ds)
                passed, truncated, tps_list, outcomes = 0, 0, [], []
                for idx in range(n_he):
                    row = he_ds[idx]
                    prompt = (
                        "Complete the following Python function accurately. Output ONLY a single ```python code block "
                        "containing the full function implementation.\n\n" + row["prompt"]
                    )
                    txt, _, _, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=max_tokens_code, timeout=req_timeout
                    )
                    if fin == "length":
                        truncated += 1
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    if sm.get("server_tps"):
                        tps_list.append(sm["server_tps"])
                    ok, note = exec_humaneval_sandbox(row["prompt"], txt, row["test"], row["entry_point"])
                    outcomes.append(bool(ok))
                    if ok:
                        passed += 1
                    if (idx + 1) % 10 == 0 or idx + 1 == n_he:
                        print(
                            f"  [{cid}] HumanEval {idx+1}/{n_he}: pass={passed}/{idx+1} ({100*passed/(idx+1):.1f}%) trunc={truncated}",
                            flush=True,
                        )
                res["scores"]["humaneval"] = {
                    "test_scope": "original tests",
                    "passed": passed,
                    "total": n_he,
                    "truncated": truncated,
                    "pass_at_1_pct": round(100.0 * passed / max(n_he, 1), 2),
                    "ci95_wilson_pct": list(wilson_ci95(passed, n_he)),
                    "mean_tps": round(sum(tps_list) / max(len(tps_list), 1), 2) if tps_list else None,
                    "outcomes": outcomes,
                }

            if gsm_ds is not None:
                n_g = min(len(gsm_ds), gsm8k_limit) if gsm8k_limit > 0 else len(gsm_ds)
                passed, truncated, tps_list, outcomes = 0, 0, [], []
                for idx in range(n_g):
                    row = gsm_ds[idx]
                    prompt = row["question"] + "\nSolve step by step concisely and end with `#### <number>`."
                    txt, _, _, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=max_tokens_math, timeout=req_timeout
                    )
                    if fin == "length":
                        truncated += 1
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    if sm.get("server_tps"):
                        tps_list.append(sm["server_tps"])
                    gold = parse_gsm8k_gold(row["answer"])
                    pred = parse_gsm8k_pred(txt)
                    try:
                        ok = abs(float(pred) - float(gold)) < 1e-4
                    except Exception:
                        ok = pred == gold
                    outcomes.append(bool(ok))
                    if ok:
                        passed += 1
                    if (idx + 1) % 20 == 0 or idx + 1 == n_g:
                        print(
                            f"  [{cid}] GSM8K {idx+1}/{n_g}: pass={passed}/{idx+1} ({100*passed/(idx+1):.1f}%) trunc={truncated}",
                            flush=True,
                        )
                res["scores"]["gsm8k"] = {
                    "passed": passed,
                    "total": n_g,
                    "truncated": truncated,
                    "acc_pct": round(100.0 * passed / max(n_g, 1), 2),
                    "ci95_wilson_pct": list(wilson_ci95(passed, n_g)),
                    "mean_tps": round(sum(tps_list) / max(len(tps_list), 1), 2) if tps_list else None,
                    "outcomes": outcomes,
                }

            if hep_ds is not None:
                n_he = min(len(hep_ds), humaneval_limit) if humaneval_limit > 0 else len(hep_ds)
                passed, truncated, tps_list, outcomes = 0, 0, [], []
                for idx in range(n_he):
                    row = hep_ds[idx]
                    prompt = (
                        "Complete the following Python function accurately. Output ONLY a single ```python code block "
                        "containing the full function implementation.\n\n" + row["prompt"]
                    )
                    txt, _, _, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=max_tokens_code, timeout=req_timeout
                    )
                    if fin == "length":
                        truncated += 1
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    if sm.get("server_tps"):
                        tps_list.append(sm["server_tps"])
                    ok, note = exec_humaneval_sandbox(row["prompt"], txt, row["test"], row["entry_point"], timeout_s=10.0, expanded=True)
                    outcomes.append(bool(ok))
                    if ok:
                        passed += 1
                    if (idx + 1) % 10 == 0 or idx + 1 == n_he:
                        print(
                            f"  [{cid}] HumanEval+ {idx+1}/{n_he}: pass={passed}/{idx+1} ({100*passed/(idx+1):.1f}%) trunc={truncated}",
                            flush=True,
                        )
                res["scores"]["humaneval_plus"] = {
                    "test_scope": "dataset test field",
                    "passed": passed,
                    "total": n_he,
                    "truncated": truncated,
                    "pass_at_1_pct": round(100.0 * passed / max(n_he, 1), 2),
                    "ci95_wilson_pct": list(wilson_ci95(passed, n_he)),
                    "mean_tps": round(sum(tps_list) / max(len(tps_list), 1), 2) if tps_list else None,
                    "outcomes": outcomes,
                }

            if mbpp_ds is not None:
                n_m = min(len(mbpp_ds), mbpp_limit) if mbpp_limit > 0 else len(mbpp_ds)
                passed, truncated, tps_list, outcomes = 0, 0, [], []
                for idx in range(n_m):
                    row = mbpp_ds[idx]
                    sample_assert = row["test_list"][0] if row.get("test_list") else ""
                    prompt = (
                        "Write a Python function to solve the following task. Match the exact function name and "
                        "signature implied by the example test. Output ONLY a single ```python code block.\n\n"
                        f"Task: {row['prompt']}\nExample test: `{sample_assert}`"
                    )
                    txt, _, _, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=max_tokens_code, timeout=req_timeout
                    )
                    if fin == "length":
                        truncated += 1
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    if sm.get("server_tps"):
                        tps_list.append(sm["server_tps"])
                    ok, note = exec_mbpp_sandbox(txt, row.get("test_imports") or [], row.get("test_list") or [])
                    outcomes.append(bool(ok))
                    if ok:
                        passed += 1
                    if (idx + 1) % 10 == 0 or idx + 1 == n_m:
                        print(
                            f"  [{cid}] MBPP+ examples {idx+1}/{n_m}: pass={passed}/{idx+1} ({100*passed/(idx+1):.1f}%) trunc={truncated}",
                            flush=True,
                        )
                res["scores"]["mbpp_plus"] = {
                    "test_scope": "test_list examples only",
                    "passed": passed,
                    "total": n_m,
                    "truncated": truncated,
                    "pass_at_1_pct": round(100.0 * passed / max(n_m, 1), 2),
                    "ci95_wilson_pct": list(wilson_ci95(passed, n_m)),
                    "mean_tps": round(sum(tps_list) / max(len(tps_list), 1), 2) if tps_list else None,
                    "outcomes": outcomes,
                }

            if math_rows:
                n_m5 = len(math_rows)
                passed, truncated, tps_list, outcomes = 0, 0, [], []
                by_lv: Dict[int, List[bool]] = {lv: [] for lv in (1, 2, 3, 4, 5)}
                for idx, row in enumerate(math_rows):
                    prompt = (
                        row["problem"]
                        + "\n\nSolve step by step concisely and put your final simplified answer inside `\\boxed{...}`."
                    )
                    txt, _, _, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": prompt}], max_tokens=max_tokens_math, timeout=req_timeout
                    )
                    if fin == "length":
                        truncated += 1
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    if sm.get("server_tps"):
                        tps_list.append(sm["server_tps"])
                    ok, _ = grade_math500(txt, str(row["answer"]))
                    outcomes.append(bool(ok))
                    lv = int(row.get("level", 3))
                    by_lv.setdefault(lv, []).append(bool(ok))
                    if ok:
                        passed += 1
                    if (idx + 1) % 10 == 0 or idx + 1 == n_m5:
                        print(
                            f"  [{cid}] MATH-500 {idx+1}/{n_m5}: pass={passed}/{idx+1} ({100*passed/(idx+1):.1f}%) trunc={truncated}",
                            flush=True,
                        )
                res["scores"]["math500"] = {
                    "passed": passed,
                    "total": n_m5,
                    "truncated": truncated,
                    "acc_pct": round(100.0 * passed / max(n_m5, 1), 2),
                    "ci95_wilson_pct": list(wilson_ci95(passed, n_m5)),
                    "by_level": {
                        f"L{lv}": {
                            "passed": sum(v),
                            "total": len(v),
                            "acc_pct": round(100.0 * sum(v) / max(len(v), 1), 2),
                        }
                        for lv, v in sorted(by_lv.items())
                        if v
                    },
                    "mean_tps": round(sum(tps_list) / max(len(tps_list), 1), 2) if tps_list else None,
                    "outcomes": outcomes,
                }

            if niah_cases:
                passed = 0
                details = []
                for nc in niah_cases:
                    txt, u, dt, fin = openai_chat(
                        port, exp.model_id, [{"role": "user", "content": nc["prompt"]}], max_tokens=512, timeout=req_timeout
                    )
                    sm = parse_omlx_request_chunk(sess.tail_omlx_log())
                    ok = nc["needle_code"] in txt
                    if ok:
                        passed += 1
                    details.append({
                        "id": nc["id"],
                        "target_tokens": nc.get("target_tokens"),
                        "depth": nc.get("depth"),
                        "passed": ok,
                        "finish_reason": fin,
                        "prompt_tok": u.get("prompt_tokens"),
                        "tps": sm.get("server_tps"),
                    })
                    print(f"  [{cid}] NIAH {nc['id']}: {'PASS' if ok else 'FAIL'} (prompt={u.get('prompt_tokens')})", flush=True)
                res["scores"]["niah"] = {"passed": passed, "total": len(niah_cases), "cases": details}

        swap_after_mb = read_swap_used_mb()
        res["swap_after_mb"] = swap_after_mb
        if swap_before_mb is not None and swap_after_mb is not None:
            res["swap_delta_mb"] = round(swap_after_mb - swap_before_mb, 2)
        else:
            res["swap_delta_mb"] = None

        all_reports[cid] = res
        suffix = f"_{out_tag}" if out_tag else ""
        out_file = BENCH_OUT_DIR / f"{prefix}{cid}{suffix}.json"
        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"[QualityBench] Saved {out_file}", flush=True)

    # Compute exact paired McNemar p-values against the first baseline config
    if len(config_ids) >= 2:
        base_id = config_ids[0]
        base_scores = all_reports[base_id]["scores"]
        for cid in config_ids[1:]:
            paired: Dict[str, Any] = {}
            for tname in ("humaneval", "humaneval_plus", "mbpp_plus", "gsm8k", "math500"):
                if tname in base_scores and tname in all_reports[cid]["scores"]:
                    b_out = base_scores[tname].get("outcomes") or []
                    c_out = all_reports[cid]["scores"][tname].get("outcomes") or []
                    if b_out and len(b_out) == len(c_out):
                        paired[tname] = {"vs": base_id, "mcnemar_exact_p": mcnemar_exact_p(b_out, c_out)}
            all_reports[cid]["paired_significance"] = paired

    tag_s = f"_{out_tag}" if out_tag else ""
    summary_prefix = f"{out_prefix}_summary" if out_prefix else "quality_summary"
    summary_file = BENCH_OUT_DIR / f"{summary_prefix}{tag_s}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    summary_file.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False))
    print(f"[QualityBench] Summary written to {summary_file}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pristine QualityBench for LuckyRoute (zero steering)")
    ap.add_argument("--dry-run", action="store_true", help="Verify datasets & sandbox without touching GPU")
    ap.add_argument("--configs", nargs="+", default=["E0_stock", "E10_joint_fast_v2", "E13_lucky_pareto"])
    ap.add_argument("--tasks", nargs="+", default=["humaneval", "gsm8k", "niah"])
    ap.add_argument("--humaneval-limit", type=int, default=164)
    ap.add_argument("--gsm8k-limit", type=int, default=200)
    ap.add_argument("--math500-limit", type=int, default=100)
    ap.add_argument("--mbpp-limit", type=int, default=100)
    ap.add_argument("--max-tokens-code", type=int, default=1536)
    ap.add_argument("--max-tokens-math", type=int, default=2048)
    ap.add_argument("--out-tag", type=str, default="")
    ap.add_argument(
        "--niah-lengths",
        nargs="+",
        type=int,
        default=[8192, 16384, 32768, 65536],
        help="Target NIAH context lengths in tokens (e.g. 65536 131072 262144 524288 1048576)",
    )
    ap.add_argument(
        "--niah-depths",
        nargs="+",
        type=float,
        default=[0.55],
        help="Needle placement depths in [0.0, 1.0] (e.g. 0.25 0.5 0.75)",
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model directory forwarded to PristineServerSession")
    ap.add_argument(
        "--paged-ssd-cache-dir",
        type=Path,
        default=None,
        help="Optional paged SSD cache directory forwarded to PristineServerSession",
    )
    ap.add_argument("--out-prefix", type=str, default="", help="Optional output filename prefix under BENCH_OUT_DIR")
    ap.add_argument("--port", type=int, default=PORT, help="Local benchmark server port")
    ap.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Request timeout in seconds (<= 0 uses timeout=None for unlimited long-context NIAH)",
    )
    args = ap.parse_args()
    if args.dry_run:
        dry_run_check()
    else:
        run_eval(
            args.configs,
            args.tasks,
            args.humaneval_limit,
            args.gsm8k_limit,
            args.math500_limit,
            args.mbpp_limit,
            args.max_tokens_code,
            args.max_tokens_math,
            args.out_tag,
            niah_lengths=args.niah_lengths,
            niah_depths=args.niah_depths,
            model_dir=args.model_dir,
            paged_ssd_cache_dir=args.paged_ssd_cache_dir,
            out_prefix=args.out_prefix,
            port=args.port,
            timeout=args.timeout,
        )


if __name__ == "__main__":
    main()
