"""One-shot, isolated grader for the local macOS HumanEval study.

The macOS interface used here is deprecated. Do not substitute an ordinary
subprocess when it is missing. The child enters a deny-by-default OS profile
before reading its input or parsing any candidate. It inherits no application
environment, additional handles or writeable output streams. Results are
returned via fixed process exit statuses. The parent also samples RSS.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

LIMIT = 160_000
MEMORY = 512*1024**2
CPU = 5
WALL = 8.
RESULT = {40: "pass", 41: "assertion", 42: "syntax", 43: "exception",
          44: "unsupported", 45: "memory", 46: "entry"}
READY = 47
_ALLOWED = frozenset((
    "array bisect cmath collections collections.abc copy dataclasses decimal enum "
    "fractions functools hashlib heapq itertools math numbers operator random re "
    "statistics string struct typing unicodedata __future__"
).split())


def _worker():
    # This function runs only in a fresh child launched with -I -S -B.
    import ast
    import ctypes
    import importlib
    import random
    import resource
    import socket

    for name in sorted(_ALLOWED):
        importlib.import_module(name)
    random.seed(157)
    for kind, limit in ((resource.RLIMIT_CPU, CPU), (resource.RLIMIT_CORE, 0),
                        (resource.RLIMIT_FSIZE, 0)):
        resource.setrlimit(kind, (limit, limit))
    sandbox = ctypes.CDLL("/usr/lib/libsandbox.dylib", use_errno=True)
    enter = sandbox.sandbox_init
    enter.argtypes = (ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p))
    enter.restype = ctypes.c_int
    err = ctypes.c_char_p()
    if enter(b"(version 1) (deny default)", 0, ctypes.byref(err)):
        return 71
    # Positive control is the already loaded worker file. Opening it must
    # now fail, and socket acquisition must be denied as well.
    try:
        with open(__file__, "rb"):
            return 72
    except PermissionError:
        pass
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return 73
    except PermissionError:
        pass
    try:
        with open("write-probe", "xb"):
            return 74
    except PermissionError:
        pass
    payload = json.loads(sys.stdin.buffer.read(LIMIT+1))
    if payload.get("probe"):
        return READY
    source = payload["code"]
    try:
        tree = ast.parse(source, filename="<answer>")
        # Bound the accepted language independently of the OS restrictions.
        # The AST filter by itself is not an execution boundary.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(x.name not in _ALLOWED for x in node.names):
                return 44
            if isinstance(node, ast.ImportFrom) and (node.level or node.module not in _ALLOWED):
                return 44
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return 44
            if isinstance(node, ast.Name) and node.id in {
                "open", "exec", "compile", "input", "__import__", "globals", "locals",
                "breakpoint", "exit", "quit", "getattr", "setattr", "delattr", "vars",
            }:
                return 44
        code = compile(tree, "<answer>", "exec", dont_inherit=True)
        context = {"__name__": "answer"}
        exec(code, context)
        candidate = context.get(payload["entry"])
        if not callable(candidate):
            return 46
        # Some official checks call a supplied prompt helper or refer to
        # the entry point by name. Do not take these helpers from an answer.
        tests = {"__name__": "checks"}
        exec(compile(payload.get("header", ""), "<header>", "exec", dont_inherit=True), tests)
        tests[payload["entry"]] = candidate
        exec(compile(payload["tests"], "<tests>", "exec", dont_inherit=True), tests)
        tests["check"](candidate)
        return 40
    except SyntaxError:
        return 42
    except AssertionError:
        return 41
    except MemoryError:
        return 45
    except BaseException:
        return 43


def execute(payload):
    if sys.platform != "darwin":
        raise RuntimeError("this isolated grader requires macOS")
    import psutil

    raw = json.dumps(payload, ensure_ascii=False).encode("utf8")
    if len(raw) > LIMIT:
        raise ValueError("grader input exceeds the supported size")
    with tempfile.TemporaryDirectory() as temp:
        # A temporary input file descriptor avoids a parent blocked writing
        # a pipe before the wall-clock and memory checks start.
        with tempfile.TemporaryFile(dir=temp) as source:
            source.write(raw)
            source.seek(0)
            child = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--worker"]
            with subprocess.Popen(child, cwd=temp, env={"LC_ALL": "C"}, stdin=source,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True, close_fds=True) as proc:
                try:
                    deadline = time.monotonic()+WALL
                    monitor = psutil.Process(proc.pid)
                    while proc.poll() is None:
                        if time.monotonic() >= deadline:
                            return "timeout"
                        try:
                            if monitor.memory_info().rss > MEMORY:
                                return "memory"
                        except psutil.NoSuchProcess:
                            break
                        time.sleep(.01)
                    status = proc.wait(timeout=.5)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=2.)
    if payload.get("probe") and status == READY:
        return "isolated"
    if status in RESULT and not payload.get("probe"):
        return RESULT[status]
    if status == -signal.SIGXCPU and not payload.get("probe"):
        return "timeout"
    if status == -signal.SIGKILL and not payload.get("probe"):
        # A SIGKILL alone does not tell us which limit, if any, was hit.
        return "killed"
    raise RuntimeError(f"grader process failed or isolation unavailable (status {status})")


def preflight():
    if execute({"probe": True}) != "isolated":
        raise RuntimeError("isolated grading did not start")
    probe = dict(entry="square", code="def square(x): return x*x")
    for expected, target in (("pass", 9), ("assertion", 8)):
        if execute(dict(probe, tests=f"def check(c): assert c(3) == {target}")) != expected:
            raise RuntimeError("grader control failed")


def package(row, text):
    """Keep the first Python fence or raw answer and preserve prompt imports."""
    match = re.search(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", text, flags=re.S | re.I)
    source = match.group(1) if match else text
    # Full function requested. Retain an indented continuation if a model
    # instead returns a direct completion of the published prompt.
    name = row["entry_point"]
    start = re.compile(r"^def[ \t]+"+re.escape(name)+r"[ \t]*\(", re.MULTILINE)
    definition = start.search(row["prompt"])
    if not definition or not name.isidentifier():
        raise ValueError("invalid entry point or prompt")
    prefix = row["prompt"][:definition.start()] if start.search(source) else row["prompt"]
    return dict(code=prefix+"\n"+source+"\n", entry=name, tests=row["test"],
                header=row["prompt"][:definition.start()])


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"] and sys.flags.isolated and sys.flags.no_site:
        os._exit(_worker())
    preflight()
    print("Isolation checks passed")

