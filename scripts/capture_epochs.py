#!/usr/bin/env python3
"""Test the epoch rule on actual verifier calls in an isolated one-stream server.

Change only the gate decisions on verification and optionally cap the proposal
to one draft. Observe every selection. Synchronizing copies invalidate timing.
Do not install this observer into a multi-request service.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import weakref

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import epoch_metal as ep
from scripts import capture_suffix_calls as cap

suite, numeric, trial, bench = cap.suite, cap.numeric, cap.trial, cap.bench
ARM = "fixed_uniform_recover"
MODES = ("call", "epoch", "epoch_short", "call_short")
DEFAULT_DIR = ROOT / "artifacts"
BANNER = "[LuckyRoute] instrumented verifier policy "


def settings(mode):
    if mode not in MODES:
        raise ValueError("unknown verification mode")
    return mode.startswith("epoch"), mode.endswith("_short")


class EpochObserver(cap.Observer):
    """The outer observer owns synchronization, recording and layer-order checks."""

    def __init__(self, folder, mode, mx, bg):
        super().__init__(folder)
        self.use_epoch, self.short = settings(mode)
        self.mx, self.bg = mx, bg
        self.sequence = self.snapshot = self.pending = None
        self.step = None

    def cycle(self, method):
        @wraps(method)
        def run(batch, state, *args, **kwargs):
            step, accepted, rejects = cap._stats(state)
            if (kwargs.get("commit_cache") is not None or kwargs.get("defer_commit")
                    or list(batch.uids) != [state.uid] or not self.bg._is_greedy(batch)):
                raise RuntimeError("requires a single greedy sequence with immediate commit")
            if step == 0:
                self.snapshot = ep.EpochState.empty(cap.LAYERS, cap.K)
                self.sequence = weakref.ref(state)
                self.digest = hashlib.sha256()
                self.step = 0
            if self.step != step or self.sequence() is not state:
                raise RuntimeError("interleaved or stale verifier state")
            if self.short:
                self.bg._clip_block_drafts(state, 1)
            self.pending = []
            pos = batch.prompt_cache[0].size()
            self.step = None  # Fail closed if any part of verification raises.
            try:
                result = method(batch, state, *args, **kwargs)
                end, total, rejected = cap._stats(state)
                kept = 1+total-accepted
                width, = self.event["calls"]
                if (end != step+1 or state.live_depth is not None or not 1 <= kept <= width
                        or batch.prompt_cache[0].size()-pos != kept
                        or rejected-rejects != int(kept < width)
                        or len(self.pending) != cap.LAYERS):
                    raise RuntimeError("inconsistent acceptance, layer count or cache advance")
                self.event["position"] = self.snapshot.position
                self.event["prefix"] = []
                for item in self.event.pop("inputs")[:kept]:
                    self.digest.update(int(item).to_bytes(4, "little"))
                    self.event["prefix"].append(self.digest.hexdigest()[:16])
                self.snapshot = self.snapshot.advance(self.pending, kept, xp=self.mx)
                self.step = end
                return result
            finally:
                self.pending = None
        return super().cycle(run)

    def backbone(self, method):
        observe = super().backbone(method)

        @wraps(method)
        def run(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
            if self.event is not None and n_confirmed:
                if (self.event["calls"] or n_confirmed != 1 or len(inputs.shape) != 2
                        or not 1 <= inputs.shape[1] <= (2 if self.short else ep.WIDTH)):
                    raise RuntimeError("unexpected verifier geometry")
                self.event["inputs"] = np.array(inputs).ravel().tolist()
            return observe(model, inputs, cache, n_confirmed, capture_layer_ids)
        return run

    def decisions(self, rt):
        method = rt.route_speculative_batch_union
        mx, params = self.mx, {}

        def choose(lid, scores, base_bias, in_ram, topk, scale, version, slots):
            if self.use_epoch:
                if scale not in params:
                    params[scale] = mx.array([scale, trial.UNIFORM_DELTA], dtype=mx.float32)
                g = scores.astype(mx.float32).reshape(-1, cap.EXPERTS)
                b = base_bias.astype(mx.float32)
                ids, weights = ep.route_epoch(g, b, slots, params[scale], topk,
                                               self.snapshot.history[lid], uniform=True)
            else:
                ids, weights = method(lid, scores, base_bias, in_ram, topk, scale, version, slots)
            self.pending.append(ids)
            return ids, weights

        observe = super().gate(choose, mx)

        @wraps(method)
        def route(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if not self.inside:
                return method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            slots = rt._logical_mask(lid, scores)
            return observe(lid, scores, base_bias, slots, topk, route_scale, 0, slots)
        return route


def instrument(folder, mode, *args, **kwargs):
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.logical_routing import FrozenMassRuntime
    from luckyroute.omlx_plugin import load_profile_runtime

    rt = load_profile_runtime(*args, **kwargs)
    if (not isinstance(rt, FrozenMassRuntime) or not rt.uniform or rt.paid
            or rt.limits != (trial.UNIFORM_DELTA,)*cap.LAYERS
            or hasattr(bg._run_verify_cycle_chain, "_luckyroute_observer")):
        raise RuntimeError("unexpected decision rule or duplicate installation")
    observer = EpochObserver(folder, mode, mx, bg)
    bg._run_verify_cycle_chain = observer.cycle(bg._run_verify_cycle_chain)
    bg._run_verify_cycle_chain._luckyroute_observer = True
    bg._call_backbone_captured = observer.backbone(bg._call_backbone_captured)
    rt.route_speculative_batch_union = observer.decisions(rt)
    print(BANNER + mode, flush=True)
    return rt


def plan(pilot=False, model=None):
    blocks, tokens, _ = numeric.serving_pilot()
    config = numeric.profiles(blocks, tokens)
    variants = config["profiles"]
    variants[ARM] = dict(variants["uniform_recover"],
                         logical_residents=variants["fixed_uniform"]["logical_residents"])
    data = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    prompts = trial.prompt_set()
    if pilot:
        prompts = prompts[:2]
    info = numeric.runtime_manifest(data, model)
    info.update(items=[dict(name=p.name, measured=p.measured, max_tokens=p.max_tokens,
                            prompt_sha256=numeric.digest(p.content.encode())) for p in prompts],
                epoch_width=ep.WIDTH, modes=list(MODES), pilot=pilot)
    for p in map(Path, (__file__, ep.__file__, cap.__file__, suite.__file__)):
        info["sha256"][p.name] = numeric.digest(p.read_bytes())
    if model is not None:
        import omlx
        patch = Path(omlx.__file__).resolve().parent/"patches"
        for p in (patch/"mlx_lm_mtp/batch_generator.py", patch/"deepseek_v41/mtp.py"):
            info["sha256"][p.name] = numeric.digest(p.read_bytes())
    return info, prompts, data


def capture(mode, spec, model_dir, prompts, data):
    settings(mode)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        profiles = path/"profiles.json"
        profiles.write_bytes(data)
        package = path/"moe_hotroute"
        package.mkdir()
        (package/"__init__.py").touch()
        (package/"omlx_plugin.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from functools import partial\n"
            "from scripts.capture_epochs import instrument\n"
            f"load_profile_runtime = partial(instrument, {str(path)!r}, {mode!r})\n")
        env = dict(bench.FULL_STACK_V41_ENV, OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE=ARM,
                   OMLX_V41_HOT_INIT_K=str(numeric.HOT_INIT), OMLX_V41_HOT_INIT_ASYNC="0",
                   OMLX_HOTROUTE_REPO=tmp, OMLX_HOTROUTE_PROFILES_JSON=str(profiles),
                   OMLX_HOTROUTE_HEAD2_WEIGHTS=str(trial.HEAD))
        result = bench.run_mode_live(
            spec, bench.ModeExecutionPlan(ARM, "Verifier partition study", None, env), prompts,
            sys.executable, str(model_dir), bench.DEFAULT_PORT, startup_timeout_s=300,
            verify_profile=True, required_log=[*numeric.required_log_markers(ARM), BANNER+mode],
            guard_tier=numeric.GUARD, score=suite.score_visible_content)
        records, ids = cap.cycles(path)
    if list(result["prompts"]) != [p.name for p in prompts]:
        raise RuntimeError("unexpected request order")
    rows = [{key: row.get(key) for key in ("completion_tokens", "mtp_tokens", "mtp_cycles",
                                          "measured", "score", "text_sha16")}
            for row in result["prompts"].values()]
    info = dict(mode=mode, cycles=records, requests=rows, profile=result["mode"],
                profile_verified=result["profile_verified"], swap_delta_mb=result["swap_delta_mb"],
                evidence="Instrumented live verification. Timings excluded.")
    return info, ids


def run(args):
    if args.live and os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh for --live")
    if args.pilot and args.directory.resolve() == DEFAULT_DIR.resolve():
        raise ValueError("choose a separate pilot directory")
    spec = replace(bench.DEFAULT_MODEL_SPECS[0], resident_fraction=trial.RESIDENT_FRACTION)
    runtime, prompts, data = plan(args.pilot, args.model_dir/spec.name if args.live else None)
    for mode in args.modes:
        path = args.directory/f"epochs_{mode}.npz"
        print("Instrumented", mode, len(prompts), "requests with warm-up")
        if not args.live:
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            raise FileExistsError(path.name)
        info, ids = capture(mode, spec, args.model_dir, prompts, data)
        info["runtime"] = runtime
        with path.open("xb") as f:
            np.savez_compressed(f, info=json.dumps(info, allow_nan=False), shortlists=ids)
        print("Saved", len(info["cycles"]), "calls", ids.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=Path(bench.DEFAULT_MODEL_DIR))
    ap.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--pilot", action="store_true")
    run(ap.parse_args())
