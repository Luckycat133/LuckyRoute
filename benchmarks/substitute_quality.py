#!/usr/bin/env python3
"""Teacher-forced transfer to mathematics and Python with simulated residency.

Use only trusted local Arrow data. No generated answers, program execution,
acceptance rates, actual load counts or timing claims. Each text group gets
a fresh attention cache. Every policy sees the same teacher-forced tokens.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as q
from luckyroute import filler_exchange as fx
from luckyroute._safety import atomic_write_text
from scripts.bench_vnext_e2e import hot_start_payload

PLAN = ROOT/"artifacts/substitute_plan.json"
OUTPUT = ROOT/"benchmarks/results/substitute_quality.json"
FROZEN = "464bacdf4d054d84dc0f46a2b368620b13aba9557130c51245dd81ca29c80774"
LENGTH, GROUPS, LAYERS = 512, 24, 40
MODES = ("exact", "proposal", "restricted", "full", "exchange")
DATA = {
    "math": ("HuggingFaceH4/MATH-500", "problem", "solution", 500, 500, 7029),
    "code": ("evalplus/mbppplus", "prompt", "code", 378, 376, 7039),
}
PRIMARY = ("Relative teacher-forced perplexity of restricted recovery versus sorted uniform proposals "
           "separately on each corpus. Paired resampling of whole groups. Further contrasts exploratory.")
FIELDS = ("full_changes", "exchange_changes", "exchange_vs_full", "full_tv_increases",
          "exchange_tv_increases", "full_strict_gains", "exchange_strict_gains", "union_errors",
          "overlap_errors", "score_errors", "full_gain", "exchange_gain", "full_tv_delta",
          "exchange_tv_delta")
TOL = 2e-6


def groups(dataset, kind, encode):
    """Keep the first example per exact question and never split it across groups."""
    name, prompt, completion, n, unique, seed = DATA[kind]
    if len(dataset) != n:
        raise ValueError("wrong dataset size")
    seen, docs, order = set(), {}, []
    for i, row in enumerate(dataset):
        question, solution = row[prompt], row[completion]
        if not question.strip() or not solution.strip():
            raise ValueError("empty question or reference")
        if question in seen:
            continue
        seen.add(question)
        order.append(i)
        docs[i] = question.rstrip()+"\n"+solution.strip()
    if len(order) != unique:
        raise ValueError("unexpected duplicate prompts")
    random.Random(seed).shuffle(order)
    records, chunks = [], []
    for i in range(GROUPS):
        indices = order[i*unique//GROUPS:(i+1)*unique//GROUPS]
        text = "\n\n".join(docs[k] for k in indices)
        tokens = encode(text)
        if len(tokens) <= LENGTH:
            raise ValueError("undersized group")
        x = np.asarray(tokens[:LENGTH+1], dtype="<i8")
        records.append(dict(indices=indices, source_sha256=q.digest(text.encode()),
                            token_count=len(tokens), span_sha256=q.digest(x.tobytes())))
        chunks.append(x)
    return dict(dataset=name, fields=[prompt, completion], seed=seed, groups=records), chunks


def make_plan(paths, model):
    from datasets import Dataset
    from tokenizers import Tokenizer
    path = model/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    inventories, chunks = {}, {}
    for kind in DATA:
        inventories[kind], chunks[kind] = groups(Dataset.from_file(str(paths[kind])), kind, encode)
    plan = dict(
        primary=PRIMARY, modes=list(MODES), targets=LENGTH, width=q.WIDTH, k=q.K,
        uniform_penalty=q.UNIFORM_DELTA, tokenizer_sha256=q.digest(path.read_bytes()),
        mask_sha256=q.digest(q.masks_and_penalties()[0].tobytes()),
        policy_sha256=q.digest(Path(fx.__file__).read_bytes()),
        corpora=inventories, bootstrap=dict(unit="group", seed=702, replicates=10000),
        scope="Group prefixes include prompts and references. No task scoring. Reuse the archived "
              "logical roster. Fixed-input comparison uses the restricted trajectory only. Compare "
              "separate forward passes for downstream vocabulary effects.")
    return plan, chunks


def read_plan(path=PLAN):
    raw = path.read_bytes()
    if q.digest(raw) != FROZEN:
        raise ValueError("changed transfer plan")
    p = json.loads(raw)
    if (p["policy_sha256"] != q.digest(Path(fx.__file__).read_bytes())
            or p["mask_sha256"] != q.digest(q.masks_and_penalties()[0].tobytes())
            or p["primary"] != PRIMARY or p["modes"] != list(MODES) or p["targets"] != LENGTH
            or p["uniform_penalty"] != q.UNIFORM_DELTA or p["k"] != q.K or p["width"] != q.WIDTH):
        raise ValueError("changed proposal, placement or transfer settings")
    return p


def fixed_inputs(xp, z, g, hot, choices):
    """Evaluate all decisions at identical inputs on the restricted trajectory."""
    native, proposal, ref, full, exchange = choices
    experts = len(hot)

    def total(values, ids):
        return xp.sum(xp.take_along_axis(values, ids, axis=1), axis=1)

    native_mass = total(g, native)

    def measure(ids):
        mask = fx.mg.membership(ids, experts, xp=xp)
        overlap = xp.take_along_axis(mask, native, axis=1)
        common = xp.sum(xp.take_along_axis(g, native, axis=1)*overlap, axis=1)
        tv = 1.-common/xp.maximum(native_mass, total(g, ids))
        seen = fx.mg.visible_prefix(ids, experts, q.WIDTH, xp=xp) & ~hot
        return total(z, ids), tv, overlap, seen

    base, tv, common, seen = measure(ref)
    high, a, shared_a, union_a = measure(full)
    safe, b, shared_b, union_b = measure(exchange)
    target = fx.mg.visible_prefix(proposal, experts, q.WIDTH, xp=xp) & ~hot
    bad_union = (target != seen) | (target != union_a) | (target != union_b)
    bad_overlap = (common != shared_a) | (common != shared_b)
    bad_score = (safe < base-TOL) | (high < safe-TOL)

    def changes(x, y):
        return xp.sum(xp.any(x != y, axis=1).astype(xp.int32))

    return (changes(ref, full), changes(ref, exchange), changes(exchange, full),
            xp.sum(a > tv+TOL), xp.sum(b > tv+TOL), xp.sum(high > base+TOL),
            xp.sum(safe > base+TOL), xp.sum(xp.any(bad_union, axis=1)),
            xp.sum(xp.any(bad_overlap, axis=1)), xp.sum(bad_score),
            xp.sum(high-base), xp.sum(safe-base), xp.sum(a-tv), xp.sum(b-tv))


class Selector:
    def __init__(self):
        self.layers = []

    def __call__(self, xp, mode, z, g, hot, penalty, scale, tau):
        if mode == "exact":
            return q._order(xp, z, q.K)
        choices = fx.route(z, g, hot, q.K, q.UNIFORM_DELTA, q.WIDTH, xp=xp)
        if mode == "restricted":
            self.layers.append(fixed_inputs(xp, z, g, hot, choices))
        return getattr(choices, mode)

    def collect(self, xp):
        if len(self.layers) != LAYERS:
            raise RuntimeError("missing fixed-input layer checks")
        rows = xp.stack([xp.stack([v.astype(xp.float32) for v in layer]) for layer in self.layers])
        sums = np.asarray(rows, dtype=np.float64).sum(axis=0)
        self.layers.clear()
        return {key: (int(x) if i < 10 else float(x)) for i, (key, x) in enumerate(zip(FIELDS, sums))}


def sources():
    return {p.name: q.digest(p.read_bytes()) for p in (
        Path(__file__), Path(fx.__file__), Path(q.__file__), Path(fx.mg.__file__),
        ROOT/"scripts/replay_verification.py", q.GRID, q.PROFILE, q.HEAD, q.THRESHOLDS)}


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    plan, corpus = make_plan(dict(math=args.math, code=args.code), args.model)
    if args.freeze:
        with args.plan.open("x") as f:
            json.dump(plan, f, indent=2, allow_nan=False)
            f.write("\n")
        print(q.digest(args.plan.read_bytes()))
        return
    if plan != read_plan(args.plan):
        raise ValueError("unexpected text or policy")
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")
    if args.out.exists():
        raise FileExistsError("use a fresh result path")
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load

    # The process entry point sets this before importing the offload module.
    seed = hot_start_payload()
    manifest = Path(os.environ.get("OMLX_V41_HOT_MANIFEST", ""))
    if os.environ.get("OMLX_V41_HOT_SAVE") != "0" or not manifest.is_file() or manifest.read_bytes() != seed:
        raise ValueError("need a private, read-only training ranking")
    mx.set_cache_limit(128 * 1024**2)
    if hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(min(160 * 1024**3, int(mx.device_info()["max_recommended_working_set_size"])))
    model, _ = load(str(args.model), engram_ssd_offload=True, preserve_mtp=False,
                    moe_expert_offload_resident_fraction=q.RESIDENT_FRACTION,
                    ced_prefill=False, a8_prefill=False)
    selector = Selector()
    exp = q.Experiment(mx, model, selector)
    report = dict(complete=False, plan_sha256=FROZEN, sources=sources(), model="DeepSeek-V4.1",
                  hardware=mx.device_info().get("device_name", platform.machine()),
                  versions={k: version(k) for k in ("mlx", "omlx", "datasets", "tokenizers")},
                  model_files={k: q.digest((args.model/k).read_bytes()) for k in
                               ("config.json", "tokenizer.json", "model.safetensors.index.json")},
                  hot_start_sha256=q.digest(seed), physical_fraction=q.RESIDENT_FRACTION,
                  evidence="GPU teacher forcing with simulated logical requests", corpora={})

    def hook(gate, x, image_mask=None, sequence_start=False):
        return exp.gate(gate, x, image_mask, sequence_start)

    exp.cls.__call__ = hook
    try:
        for name, chunks in corpus.items():
            results = report["corpora"][name] = []
            for i, chunk in enumerate(chunks):
                row, teacher = {}, None
                for mode in MODES:
                    score, ref = exp.forward(chunk, mode, teacher, False)
                    if mode == "exact":
                        teacher = ref
                        checked = len(exp.checks)
                    row[mode] = score
                    if mode == "restricted":
                        checks = selector.collect(mx)
                    print(f"span {i+1}/{GROUPS} {name} {mode} NLL {score['nll']:.6f}", flush=True)
                results.append(dict(scores=row, check=checks, native_checks=checked,
                                    span_sha256=q.digest(chunk.tobytes())))
                atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False)+"\n")
    finally:
        exp.cls.__call__ = exp.native
    if manifest.read_bytes() != seed:
        raise RuntimeError("private seed changed during the run")
    report["complete"] = True
    atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--math", required=True, type=Path)
    p.add_argument("--code", required=True, type=Path)
    p.add_argument("--model", type=Path, default=Path(q.DEFAULT_MODEL_DIR)/q.DEFAULT_MODEL_SPECS[0].name)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--plan", type=Path, default=PLAN)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.live:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"training.json"
            path.write_bytes(hot_start_payload())
            os.environ.update(OMLX_V41_HOT_MANIFEST=str(path), OMLX_V41_HOT_SAVE="0",
                              OMLX_V41_HOT_INIT_ASYNC="0", OMLX_V41_HOT_INIT_K="168",
                              OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE="off")
            run(args)
    else:
        run(args)
