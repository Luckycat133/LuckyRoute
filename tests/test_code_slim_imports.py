"""Regression tests for Phase-1 safe codebase slimming and lazy imports."""

from __future__ import annotations

import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
LUCKYROUTE_DIR = REPO_ROOT / "luckyroute"


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_and_package_do_not_eagerly_import_numpy_or_mlx() -> None:
    proc = _run_python(
        "import sys, luckyroute, luckyroute.cli\n"
        'assert "numpy" not in sys.modules, "numpy loaded"\n'
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_facades_and_modules_do_not_eagerly_import_mlx() -> None:
    modules = [
        "luckyroute.dynamic_router",
        "luckyroute.batch_scheduler",
        "luckyroute.tiered_precision",
        "luckyroute.unified_engine",
        "luckyroute.generalize_eval",
        "luckyroute.omlx_plugin",
        "luckyroute.collect",
        "luckyroute.eval_pareto",
    ]
    code = (
        "import sys\n"
        + "\n".join(f"import {m}" for m in modules)
        + "\nassert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_no_hardcoded_private_paths_in_luckyroute() -> None:
    offenders: list[str] = []
    for path in sorted(LUCKYROUTE_DIR.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "/Users/" in line or "/Volumes/" in line:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "Found hardcoded private paths:\n" + "\n".join(offenders)


def test_is_strict_int_before_and_after_numpy() -> None:
    proc = _run_python(
        "import sys\n"
        "from luckyroute._safety import is_strict_int\n"
        "assert 'numpy' not in sys.modules\n"
        "assert is_strict_int(3) is True\n"
        "assert is_strict_int(True) is False\n"
        "assert is_strict_int(False) is False\n"
        "assert is_strict_int(3.0) is False\n"
        "import numpy as np\n"
        "assert is_strict_int(np.int64(7)) is True\n"
        "assert is_strict_int(np.bool_(True)) is False\n"
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
