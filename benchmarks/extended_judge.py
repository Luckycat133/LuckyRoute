"""Run the locally cached extended Python tests on the same packaged program.

The original, hashed HumanEval worker owns the OS sandbox, AST policy,
stdio protocol, resource limits and result codes. Extended tests require
NumPy and a larger message. Load that trusted library before entering
the sandbox. Keep the generated program's import allowlist unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

LIMIT = 2 * 1024**2
# Some test bundles compute the expected value for each input inside
# the worker. Give all extended programs the same longer allowance.
CPU, WALL = 30, 45.


def _worker(numpy_root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("original_judge", Path(__file__).with_name("code_judge.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.append(numpy_root)
    import numpy as np
    # Resolve dependencies needed by the reference tests before lock-down.
    if (Path(np.__file__).resolve().parents[1] != Path(numpy_root)
            or not np.allclose([1.], [1.]) or not __debug__):
        return 75
    module.LIMIT = LIMIT
    module.CPU = CPU
    return module._worker()


def execute(payload):
    """Run only with trusted local tests and the exact same isolated worker."""
    if sys.platform != "darwin":
        raise RuntimeError("extended checks require macOS sandboxing")
    import numpy as np
    import psutil
    from benchmarks import code_judge as judge

    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > LIMIT:
        raise ValueError("grader input exceeds supported size")
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile(dir=temp) as source:
        source.write(raw)
        source.seek(0)
        command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
                   "--worker", str(Path(np.__file__).resolve().parents[1])]
        env = {"LC_ALL": "C", "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        with subprocess.Popen(command, cwd=temp, env=env, stdin=source, close_fds=True,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True) as proc:
            try:
                monitor = psutil.Process(proc.pid)
                deadline = time.monotonic()+WALL
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        return "timeout"
                    try:
                        if monitor.memory_info().rss > judge.MEMORY:
                            return "memory"
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(.01)
                status = proc.wait(timeout=.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.)
    if payload.get("probe") and status == judge.READY:
        return "isolated"
    if not payload.get("probe"):
        if status in judge.RESULT:
            return judge.RESULT[status]
        if status in (-signal.SIGXCPU, -signal.SIGKILL):
            return "timeout" if status == -signal.SIGXCPU else "killed"
    raise RuntimeError(f"extended worker failed or sandbox unavailable (status {status})")


def preflight():
    if execute({"probe": True}) != "isolated":
        raise RuntimeError("isolation probe failed")
    fixture = dict(code="def square(x): return x*x", entry="square")
    for target, verdict in ((9, "pass"), (8, "assertion")):
        tests = f"import numpy as np\ndef check(c): assert np.allclose([c(3)], [{target}])"
        if execute(dict(fixture, tests=tests)) != verdict:
            raise RuntimeError("extended control failed")


if __name__ == "__main__":
    if (len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.flags.isolated
            and sys.flags.no_site and sys.flags.dont_write_bytecode and sys.platform == "darwin"):
        os._exit(_worker(sys.argv[2]))
    raise SystemExit("Use the paired extended checks driver.")
