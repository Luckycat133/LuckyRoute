"""Launch a single-use verifier plugin without altering the serving installation."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

from scripts import capture_epochs as hooks

ROOT = Path(__file__).resolve().parents[1]
numeric, bench = hooks.numeric, hooks.bench


def start(adapter, folder):
    """Record raw proposal sizes separately from the post-clip verifier stream."""
    stream = (Path(folder)/"proposals.bin").open("xb", buffering=0)

    def proposed(step, width, copied):
        if not 1 <= width <= 127:
            raise ValueError("proposal width outside log format")
        raw = (b"\0" if step == 0 else b"")+bytes([width | (128 if copied else 0)])
        if stream.write(raw) != len(raw):
            raise OSError("incomplete proposal record")

    adapter.on_proposal = proposed
    return adapter.start()


def decode(trace, count):
    parts = trace.split(b"\0")
    if len(parts) != count+1 or parts[0] or not all(parts[1:]):
        raise ValueError("cycle trace and request count differ")
    return [x.hex() for x in parts[1:]]


def serve(block, mode, spec, model_dir, prompts, gold, payload, *, module, banner, description):
    if module not in ("bench_pin_serving", "bench_prior_serving", "bench_partition_tasks"):
        raise ValueError("unexpected worker module")

    def score(p, text, finish):
        return dict(numeric.grade(text, gold[p.name], finish), visible_sha256=numeric.digest(text.encode()))

    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        profile = folder/"profiles.json"
        profile.write_bytes(payload)
        pkg = folder/"moe_hotroute"
        pkg.mkdir()
        (pkg/"__init__.py").touch()
        (pkg/"omlx_plugin.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from functools import partial\n"
            f"from scripts.{module} import attach\n"
            f"load_profile_runtime = partial(attach, {tmp!r}, {mode!r})\n")
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=hooks.ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profile),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(hooks.trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(mode, f"{description} group {block+1}", None, env), prompts,
            sys.executable, str(model_dir), bench.DEFAULT_PORT, startup_timeout_s=300, verify_profile=True,
            required_log=[*numeric.required_log_markers(hooks.ARM), banner+mode],
            guard_tier=numeric.GUARD, score=score)
        raw = (folder/"calls.bin").read_bytes()
        proposals = decode((folder/"proposals.bin").read_bytes(), len(prompts))
    result.pop("env_overrides")
    result.pop("omlx_repo")
    rows = result["prompts"]
    if list(rows) != [p.name for p in prompts]:
        raise RuntimeError("different prompt order")
    for row, log in zip(rows.values(), proposals):
        if len(log) != 2*row["mtp_cycles"]:
            raise ValueError("proposal and verifier counts differ")
        row["proposal_log"] = log
    return result, raw
