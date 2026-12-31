#!/usr/bin/env python3
"""Observe DSpark verifier cycles and decisions in a disposable single-user server.

The observer synchronizes at score hooks. Timings are invalid for serving
comparisons. Only integer shortlists and counts are retained. The runtime,
verifier outputs, acceptance and rollback are delegated without changes.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import wraps
import json
import os
from pathlib import Path
import sys
import tempfile
import threading

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import bench_numeric as numeric, bench_routing_state as suite

trial, bench = numeric.trial, numeric.bench
LAYERS, EXPERTS, K, WIDTH = 40, 384, 6, 8
BANNER = "[LuckyRoute] isolated cycle observer active"
ARCHIVE = ROOT / "artifacts/verifier_calls.npz"
ARM = "uniform_recover"


def rank(keys, slots, k, penalty):
    """Return the native and the first-pass IDs, both in unmodified order."""
    if (keys.ndim != 2 or not keys.size or keys.shape[1] > 65536 or slots.shape != keys.shape[1:]
            or keys.dtype != np.float32 or not np.isfinite(penalty) or penalty < 0
            or not np.isfinite(keys).all() or slots.dtype.kind != "i"
            or not 1 <= k <= (slots >= 0).sum()):
        raise ValueError("invalid hook values")
    native = np.argsort(-keys, axis=-1, kind="stable")[:, :k]
    adjusted = keys-np.float32(penalty)*(slots < 0)
    first = np.argsort(-adjusted, axis=-1, kind="stable")[:, :k]
    mask = np.zeros_like(keys, bool)
    np.put_along_axis(mask, first, True, axis=1)
    first = np.argsort(-np.where(mask, keys, -np.inf), axis=-1, kind="stable")[:, :k]
    return native.astype(np.uint16), first.astype(np.uint16)


def _stats(state):
    s = state.stats
    return int(s.cycles), int(s.accepts)+int(s.copy_accepted), int(s.rejects)


class Observer:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.event = None
        self.inside = False
        self.serial = 0
        self.owner = None

    def cycle(self, method):
        @wraps(method)
        def wrapped(batch, state, *args, **kwargs):
            if self.event is not None or kwargs.get("verify_result") is not None:
                raise RuntimeError("requires one synchronous verification stream")
            step, prior, prior_rejects = _stats(state)
            self.owner = threading.get_ident()
            self.event = dict(step=step, calls=[], layers=[])
            try:
                before = batch.prompt_cache[0].size()
                result = method(batch, state, *args, **kwargs)
                end, total, rejected = _stats(state)
                advance = batch.prompt_cache[0].size()-before
                if end != step+1:
                    raise RuntimeError("cycle counter did not advance by one")
                meta = self.event
                meta.update(kept=1+total-prior, reject=rejected-prior_rejects, advance=int(advance),
                            sized=state.live_depth is not None)
                layers = meta.pop("layers")
                data = np.stack(layers, axis=2) if layers else np.empty(0, np.uint16)
                path = self.folder/f"cycle_{self.serial:06}.npz"
                with path.open("xb") as f:
                    np.savez(f, data=data, meta=json.dumps(meta, allow_nan=False))
                self.serial += 1
                return result
            finally:
                self.event = None
                self.owner = None
        return wrapped

    def backbone(self, method):
        @wraps(method)
        def wrapped(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
            track = self.event is not None and n_confirmed
            if track:
                if self.owner != threading.get_ident() or self.inside or inputs.shape[0] != 1:
                    raise RuntimeError("overlapping verification inputs")
                self.event["calls"].append(int(inputs.shape[1]))
                self.inside = True
            try:
                return method(model, inputs, cache, n_confirmed=n_confirmed,
                              capture_layer_ids=capture_layer_ids)
            finally:
                if track:
                    self.inside = False
        return wrapped

    def gate(self, method, mx):
        @wraps(method)
        def wrapped(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if self.inside:
                width = scores.size//EXPERTS
                if (self.owner != threading.get_ident() or not 1 <= width <= WIDTH
                        or lid != len(self.event["layers"]) or topk != K or slot_table is None):
                    raise RuntimeError("unexpected layer order, batch or width")
                g = np.array(scores.astype(mx.float32)).reshape(width, EXPERTS)
                bias = np.array(base_bias, dtype=np.float32)
                original, first = rank(g+bias, np.array(slot_table), K, trial.UNIFORM_DELTA)
            result = method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            if self.inside:
                actual = np.array(result[0]).reshape(width, K)
                if actual.dtype.kind not in "iu" or actual.min() < 0 or actual.max() >= EXPERTS:
                    raise RuntimeError("invalid live selections")
                self.event["layers"].append(np.stack((original, first, actual.astype(np.uint16))))
            return result
        return wrapped


def instrument(folder, *args, **kwargs):
    """This function runs only in the temporary benchmark process."""
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if (not rt.uniform or not all(x == trial.UNIFORM_DELTA for x in rt.limits)
            or hasattr(bg._run_verify_cycle_chain, "_luckyroute_observer")):
        raise RuntimeError("wrong routing policy or duplicate installation")
    observer = Observer(folder)
    bg._run_verify_cycle_chain = observer.cycle(bg._run_verify_cycle_chain)
    bg._run_verify_cycle_chain._luckyroute_observer = True
    bg._call_backbone_captured = observer.backbone(bg._call_backbone_captured)
    rt.route_speculative_batch_union = observer.gate(rt.route_speculative_batch_union, mx)
    print(BANNER, flush=True)
    return rt


def adapter(temp):
    package = temp / "moe_hotroute"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "omlx_plugin.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from functools import partial\n"
        "from scripts.capture_suffix_calls import instrument\n"
        f"load_profile_runtime = partial(instrument, {str(temp)!r})\n")


def cycles(folder):
    meta, arrays = [], []
    for path in sorted(folder.glob("cycle_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            record, data = json.loads(str(f["meta"])), f["data"]
        meta.append(record)
        if (len(record["calls"]) != 1 or data.shape != (3, record["calls"][0], LAYERS, K)
                or data.dtype != np.uint16):
            raise ValueError(f"unexpected geometry in {path.name} {record} {data.shape}")
        arrays.append(data)
    if not arrays:
        raise ValueError("no verification cycles recorded")
    return meta, np.concatenate(arrays, axis=1)


def run(args):
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=trial.RESIDENT_FRACTION)
    model = args.model_dir / spec.name if args.live else None
    manifest, prompts, data = suite.build_plan(model)
    if args.pilot:
        prompts = prompts[:2]
    manifest.pop("rounds")
    manifest.pop("order")
    manifest["items"] = manifest["items"][:len(prompts)]
    if not args.live:
        print("DSpark score observation", ARM, len(prompts), "including warm-up")
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.out.exists() or args.pilot and args.out == ARCHIVE:
        raise FileExistsError("choose a fresh output and a separate pilot path")
    import omlx
    package = Path(omlx.__file__).resolve().parent
    files = {p.name: numeric.digest(p.read_bytes()) for p in (
        Path(__file__), Path(suite.__file__), package/"patches/mlx_lm_mtp/batch_generator.py",
        package/"patches/deepseek_v41/mtp.py")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        profiles = path/"profiles.json"
        profiles.write_bytes(data)
        adapter(path)
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profiles),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(ARM, "Acceptance observer", None, env), prompts,
            sys.executable, str(args.model_dir), bench.DEFAULT_PORT, startup_timeout_s=300,
            verify_profile=True, required_log=[*numeric.required_log_markers(ARM), BANNER],
            guard_tier=numeric.GUARD, score=suite.score_visible_content)
        records, ids = cycles(path)
    rows = [{key: row.get(key) for key in ("completion_tokens", "mtp_tokens", "mtp_cycles", "measured")}
            for row in result["prompts"].values()]
    meta = dict(runtime=manifest, observer=files, cycles=records, requests=rows, pilot=args.pilot,
                profile=result["mode"], profile_verified=result["profile_verified"],
                swap_delta_mb=result["swap_delta_mb"], evidence="Instrumented live calls. Timings excluded.")
    with args.out.open("xb") as f:
        np.savez_compressed(f, info=json.dumps(meta, allow_nan=False), shortlists=ids)
    print("Saved", len(records), "calls", ids.shape, "logged cycles", [r["mtp_cycles"] for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    parser.add_argument("--out", type=Path, default=ARCHIVE)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())

