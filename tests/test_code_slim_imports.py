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


def test_propose_draft_tree_with_head2_pred_scores() -> None:
    proc = _run_python(
        "import numpy as np\n"
        "from luckyroute.burst_spec import DraftTreeNode\n"
        "from luckyroute.unified_engine import UnifiedEngineConfig, UnifiedLuckyRouteEngine\n"
        "engine = UnifiedLuckyRouteEngine(\n"
        "    UnifiedEngineConfig(\n"
        "        n_layers=2,\n"
        "        n_experts=16,\n"
        "        topk=2,\n"
        "        total_slots=16,\n"
        "        cap_lo=4,\n"
        "        cap_hi=12,\n"
        "        mode=\"burst_co_design\",\n"
        "    )\n"
        ")\n"
        "prop = engine.propose_draft_tree(\n"
        "    context_tail=[1],\n"
        "    candidate_nodes=[\n"
        "        DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ()),\n"
        "        DraftTreeNode(1, 0, 1, 2, -0.2, -0.2, ()),\n"
        "    ],\n"
        "    head2_pred_scores=np.zeros((2, 2, 16), dtype=np.float32),\n"
        ")\n"
        "assert prop is not None and prop.pruned_tree is not None\n"
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_staging_audit_digests_preserved() -> None:
    proc = _run_python(
        "import json\n"
        "from scripts import audit_staging_transfer as a\n"
        "assert json.loads(a.DEFAULT_AUDIT.read_text(encoding=\"utf-8\"))[\"digests\"] == a.audit._collect_digests()\n"
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
