"""QualityBench adapter delegating execution to immutable benchmarks judges."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import math
import re
import textwrap
from typing import Any, Dict, Iterable, List, Tuple

from benchmarks import code_judge, extended_judge

_FENCE_RE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", flags=re.S | re.I)


def _extract_code(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1) if match else text


def _load_module_copy(module: Any) -> Any:
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise RuntimeError("judge module missing __file__")
    spec = importlib.util.spec_from_file_location(f"_{module.__name__.replace('.', '_')}_shim", mod_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module spec from {mod_file}")
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


def _validate_timeout(timeout_s: float) -> float:
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError("timeout_s must be a finite positive number")
    return val


def _grade(payload: Dict[str, Any], timeout_s: float, expanded: bool = False) -> Tuple[bool, str]:
    validated_timeout = _validate_timeout(timeout_s)
    base_module = extended_judge if expanded else code_judge
    shim = _load_module_copy(base_module)

    limit = shim.LIMIT
    encoded_len = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    if encoded_len > limit:
        return False, "oversize"

    current_wall = float(shim.WALL)
    shim.WALL = min(validated_timeout, current_wall)

    verdict = shim.execute(payload)
    if verdict == "pass":
        return True, "ok"
    return False, str(verdict)


def exec_humaneval_sandbox(
    prompt_code: str,
    completion: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 5.0,
    *,
    expanded: bool = False,
) -> Tuple[bool, str]:
    if not test_code or not test_code.strip():
        raise ValueError("test_code must not be empty")
    payload = code_judge.package(
        {"prompt": prompt_code, "entry_point": entry_point, "test": test_code},
        completion,
    )
    return _grade(payload, timeout_s, expanded=expanded)


def _infer_mbpp_entry(test_list: List[str]) -> str:
    direct_names: List[str] = []
    for stmt in test_list:
        tree = ast.parse(stmt, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                direct_names.append(node.func.id)

    unique_names = list(dict.fromkeys(direct_names))
    if len(unique_names) == 1:
        return unique_names[0]

    builtins_set = set(dir(builtins))
    non_builtin = [name for name in unique_names if name not in builtins_set]
    unique_non_builtin = list(dict.fromkeys(non_builtin))
    if len(unique_non_builtin) == 1:
        return unique_non_builtin[0]
    raise ValueError("unable to uniquely determine MBPP entry point from test assertions")


def exec_mbpp_sandbox(
    completion: str,
    test_imports: Iterable[str],
    test_list: List[str],
    timeout_s: float = 5.0,
) -> Tuple[bool, str]:
    if not test_list:
        raise ValueError("test_list must not be empty")
    joined_tests = "\n".join(test_list).strip()
    if not any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(joined_tests))):
        raise ValueError("test_list must contain at least one assert")

    entry = _infer_mbpp_entry(test_list)
    imports_list = [item for item in (test_imports or ()) if item]
    header = "\n".join(imports_list)
    source = _extract_code(completion)
    code = (header + "\n" if header else "") + source + "\n"
    tests = "def check(candidate):\n" + textwrap.indent("\n".join(test_list), "    ")

    payload = {
        "entry": entry,
        "code": code,
        "header": header,
        "tests": tests,
    }
    return _grade(payload, timeout_s, expanded=False)
