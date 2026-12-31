#!/usr/bin/env python3
"""Held-out teacher-forced lookahead capture on MATH-500 and MBPP+ tails.

CPU-only plan construction and --freeze; --live requires quiet_gpu_runner.sh.
No generated answers, task execution, acceptance rates, or timing claims.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import lookahead_quality as la
from benchmarks import substitute_quality as sub
from luckyroute._safety import atomic_write_text
from scripts.bench_vnext_e2e import hot_start_payload

q = sub.q
PLAN = ROOT / "artifacts/staging_plan.json"
FROZEN = "7034e210379afe0c81536ce12c71d464b1793c77eab76e1cf0ecac243e631c14"
OUTPUT = ROOT / "benchmarks/results/staging_quality.json"
ARCHIVE = ROOT / "artifacts/staging.npz"
CORPORA = ("math", "code")
TAIL_OFFSET = sub.LENGTH + 1
WINDOW_TOKENS = sub.LENGTH + 1
WINDOWS = sub.GROUPS // 2

PRIMARY_SPEC = {
    "slots": la.PLAN["slots"][1],
    "waste_per_hundred": la.PLAN["waste_per_hundred"][0],
    "fit_spans": la.FIT,
    "fit_source": "wikitext_original_4",
    "cutoff": "strict_rank_learned_once_per_ranker",
    "metric": "delta_matches_and_wasted_reads_additive_vs_selective",
    "secondary": ["net_0.5H_minus_W", "other_contrasts"],
    "bootstrap": {"unit": "window", "seed": 711, "replicates": 10000},
}


def _encode_map(model_dir):
    from tokenizers import Tokenizer
    tok_path = Path(model_dir) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    return tok_path, lambda text: tok.encode(text, add_special_tokens=False).ids


def _reconstruct_groups(ds, spec, encode):
    name, prompt, completion, n, unique, seed = spec
    if len(ds) != n:
        raise ValueError("wrong dataset size")
    seen, docs, order = set(), {}, []
    for i, row in enumerate(ds):
        question, solution = row[prompt], row[completion]
        if not question.strip() or not solution.strip():
            raise ValueError("empty question or reference")
        if question in seen:
            continue
        seen.add(question)
        order.append(i)
        docs[i] = question.rstrip() + "\n" + solution.strip()
    if len(order) != unique:
        raise ValueError("unexpected duplicate prompts")
    random.Random(seed).shuffle(order)
    out = []
    for i in range(sub.GROUPS):
        indices = order[i * unique // sub.GROUPS:(i + 1) * unique // sub.GROUPS]
        text = "\n\n".join(docs[k] for k in indices)
        tokens = encode(text)
        if len(tokens) <= TAIL_OFFSET:
            raise ValueError("undersized group tail")
        head = np.asarray(tokens[:TAIL_OFFSET], dtype="<i8")
        tail = np.asarray(tokens[TAIL_OFFSET:], dtype="<i8")
        out.append((indices, text, tokens, head, tail))
    return out


def _staging_sources():
    paths = (
        ROOT / "luckyroute/staging_score.py",
        ROOT / "luckyroute/forecast_table.py",
        ROOT / "luckyroute/prefetch_budget.py",
        ROOT / "scripts/replay_staging.py",
        ROOT / "scripts/replay_lookahead.py",
        la.REPORT,
        la.ARCHIVE,
        Path(la.__file__),
        Path(sub.__file__),
        Path(q.__file__),
    )
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing staging sources: {', '.join(missing)}")
    return {p.name: q.digest(p.read_bytes()) for p in paths}


def make_plan(paths, model):
    from datasets import Dataset
    sub_plan = sub.read_plan()
    tok_path, encode = _encode_map(model)
    tok_sha = q.digest(tok_path.read_bytes())
    if sub_plan["tokenizer_sha256"] != tok_sha:
        raise ValueError("tokenizer mismatch against substitute plan")
    mask_sha = q.digest(q.masks_and_penalties()[0].tobytes())
    sub_corpora = sub_plan["corpora"]
    seen_spans = {r["span_sha256"] for spec in sub_corpora.values() for r in spec["groups"]}
    plan_corpora, corpus = {}, {}
    for name in CORPORA:
        ds = Dataset.from_file(str(paths[name]))
        rebuilt = _reconstruct_groups(ds, sub.DATA[name], encode)
        frozen_groups = sub_corpora[name]["groups"]
        if len(rebuilt) != len(frozen_groups):
            raise ValueError("group count mismatch")
        tails, group_meta = [], []
        for idx, (indices, text, tokens, head, tail) in enumerate(rebuilt):
            fg = frozen_groups[idx]
            if (indices != fg["indices"] or len(tokens) != fg["token_count"]
                    or q.digest(text.encode()) != fg["source_sha256"]
                    or q.digest(head.tobytes()) != fg["span_sha256"]):
                raise ValueError(f"group verification failed for {name}[{idx}]")
            tails.append(tail)
            group_meta.append({"group": idx, "indices": indices, "tail_tokens": int(tail.size)})
        windows, win_meta = [], []
        for p in range(WINDOWS):
            a, b = 2 * p, 2 * p + 1
            joined = np.concatenate([tails[a], tails[b]])
            if joined.size < WINDOW_TOKENS:
                raise ValueError("undersized joined tail pair")
            win = np.asarray(joined[:WINDOW_TOKENS], dtype="<i8")
            digest = q.digest(win.tobytes())
            if digest in seen_spans:
                raise ValueError("overlapping span sha256")
            seen_spans.add(digest)
            windows.append(win)
            take_a = min(tails[a].size, WINDOW_TOKENS)
            take_b = WINDOW_TOKENS - take_a
            win_meta.append({
                "pair": [a, b], "tail_tokens": [take_a, take_b],
                "span_sha256": digest,
            })
        corpus[name] = windows
        plan_corpora[name] = {"groups": group_meta, "windows": win_meta}
    if mask_sha != sub_plan["mask_sha256"] or int(q.masks_and_penalties()[0].sum()) != 7040:
        raise ValueError("mask sha256 mismatch against substitute plan")
    layout = {
        "frozen": True,
        "count": int(q.masks_and_penalties()[0].sum()),
        "threshold": q.mass_threshold(),
        "plan": la.PLAN,
        "modes": list(la.MODES),
    }
    plan = {
        "corpora": plan_corpora, "targets": sub.LENGTH, "drop_prefix_tokens": TAIL_OFFSET,
        "sub_frozen": sub.FROZEN, "tokenizer_sha256": tok_sha, "mask_sha256": mask_sha,
        "layout": layout, "width": q.WIDTH, "primary": PRIMARY_SPEC,
        "sources": _staging_sources(),
        "boundaries": "held-out token indices; earlier studies used same documents; no independence or timing claim",
    }
    return plan, corpus


def read_plan(path=PLAN):
    raw = Path(path).read_bytes()
    digest = q.digest(raw)
    if digest != FROZEN:
        raise ValueError("changed staging plan")
    plan = json.loads(raw)
    sub.read_plan()
    if plan.get("sub_frozen") != sub.FROZEN or plan.get("width") != q.WIDTH:
        raise ValueError("staging plan contract mismatch")
    return plan


def _pack_archive(records_by_corpus, span_hashes):
    spans = np.asarray(span_hashes)
    expected_shape = (len(CORPORA), WINDOWS)
    if spans.dtype.kind != "U" or spans.shape != expected_shape:
        raise ValueError(f"invalid spans: dtype={spans.dtype}, shape={spans.shape} != {expected_shape}")
    hex_re = re.compile(r"^[0-9a-f]{64}$")
    if any(not isinstance(s, str) or not hex_re.match(s) for s in spans.ravel()):
        raise ValueError("spans must contain 64-character lowercase hex digests")
    arrays = [[], []]
    vectors = [[], []]
    expected_modes = set(la.MODES)
    for name in CORPORA:
        rows_by_mode = records_by_corpus[name]
        if set(rows_by_mode.keys()) != expected_modes or any(len(rows_by_mode[m]) != WINDOWS for m in la.MODES):
            raise ValueError(f"invalid rows_by_mode for {name}")
        for i in (0, 1):
            arrays[i].append(np.stack([np.stack([r[i] for r in rows_by_mode[m]]) for m in la.MODES]))
        for i in (2, 3):
            flat = np.concatenate([r[i] for m in la.MODES for r in rows_by_mode[m]])
            vectors[i - 2].append(np.asarray(flat, dtype=np.int8 if i == 3 else np.uint8).ravel(order="C"))
    return {
        "modes": np.asarray(la.MODES),
        "corpora": np.asarray(CORPORA),
        "spans": spans,
        "demand": np.stack(arrays[0], axis=0),
        "predicted": np.stack(arrays[1], axis=0),
        "count": np.concatenate(vectors[0], axis=0),
        "margin": np.concatenate(vectors[1], axis=0),
    }


def run(args):
    os.environ["HF_DATASETS_OFFLINE"] = os.environ["HF_HUB_OFFLINE"] = "1"
    plan, corpus = make_plan({"math": args.math, "code": args.code}, args.model)
    if args.freeze:
        with Path(args.plan).open("xb") as f:
            payload = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
            f.write(payload)
        print(q.digest(payload))
        return
    verified = read_plan(args.plan)
    if plan != verified:
        raise ValueError("plan mismatch against frozen artifact")
    if not args.live:
        return
    if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
        raise SystemExit("Use scripts/quiet_gpu_runner.sh")
    if Path(args.out).exists() or Path(args.archive).exists():
        raise FileExistsError("require no existing outputs")
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load
    seed = hot_start_payload()
    manifest = Path(os.environ.get("OMLX_V41_HOT_MANIFEST", ""))
    if os.environ.get("OMLX_V41_HOT_SAVE") != "0" or not manifest.is_file() or manifest.read_bytes() != seed:
        raise ValueError("need a private, read-only training ranking")
    mx.set_cache_limit(128 * 1024**2)
    if hasattr(mx, "set_wired_limit"):
        mx.set_wired_limit(min(160 * 1024**3, int(mx.device_info()["max_recommended_working_set_size"])))
    model, _ = load(str(args.model), engram_ssd_offload=True, preserve_mtp=False,
                    moe_expert_offload_resident_fraction=q.RESIDENT_FRACTION, ced_prefill=False, a8_prefill=False)
    self_path = Path(__file__)
    report = {
        "complete": False, "plan_sha256": q.digest(Path(args.plan).read_bytes()),
        "sources": {**_staging_sources(), **sub.sources(), self_path.name: q.digest(self_path.read_bytes())},
        "evidence_scope": "live_mlx_teacher_forced_lookahead_staging_capture",
        "model": "DeepSeek-V4.1", "hardware": mx.device_info().get("device_name", platform.machine()),
        "versions": {k: version(k) for k in ("mlx", "omlx", "datasets", "tokenizers")},
        "model_files": {k: q.digest((Path(args.model) / k).read_bytes())
                        for k in ("config.json", "tokenizer.json", "model.safetensors.index.json")},
        "hot_start_sha256": q.digest(seed), "physical_fraction": q.RESIDENT_FRACTION,
        "primary": PRIMARY_SPEC, "corpora": {},
    }
    # CPU replay simulation only; no physical staging.
    records_by_corpus, span_hashes = {}, []
    for name in CORPORA:
        records = {m: [] for m in la.MODES}
        exp = la.record_into(records)(mx, model)
        cls = exp.cls
        native = exp.native
        cls.__call__ = lambda gate, x, image_mask=None, sequence_start=False: exp.gate(gate, x, image_mask, sequence_start)
        rows = []
        report["corpora"][name] = rows
        try:
            for win_idx, chunk in enumerate(corpus[name]):
                row, teacher, checked = {}, None, None
                for mode in la.MODES:
                    score, ref = exp.forward(chunk, mode, teacher, False)
                    if mode == "exact":
                        teacher = ref
                        checked = len(exp.checks)
                        if checked != la.L:
                            raise ValueError(f"exact check count mismatch: {checked} != {la.L}")
                    row[mode] = score
                    nll_val = score.get("nll") if isinstance(score, dict) else score
                    print(f"span {win_idx + 1}/{WINDOWS} {name} {mode} nll={nll_val}", flush=True)
                    mx.clear_cache()
                rows.append({"scores": row, "native_checks": checked, "span_sha256": q.digest(chunk.tobytes())})
                atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")
        finally:
            cls.__call__ = native
        records_by_corpus[name] = records
        span_hashes.append([w["span_sha256"] for w in plan["corpora"][name]["windows"]])
        atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    if manifest.read_bytes() != seed:
        raise ValueError("private manifest changed during capture")
    packed = _pack_archive(records_by_corpus, span_hashes)
    with Path(args.archive).open("xb") as f:
        np.savez_compressed(f, **packed)
    report["archive_sha256"] = q.digest(Path(args.archive).read_bytes())
    report["complete"] = True
    atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--math", required=True, type=Path)
    ap.add_argument("--code", required=True, type=Path)
    ap.add_argument("--model", type=Path, default=Path(q.DEFAULT_MODEL_DIR) / q.DEFAULT_MODEL_SPECS[0].name)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.live:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            path.write_bytes(hot_start_payload())
            os.environ.update(OMLX_V41_HOT_MANIFEST=str(path), OMLX_V41_HOT_SAVE="0",
                              OMLX_V41_HOT_INIT_ASYNC="0", OMLX_V41_HOT_INIT_K="168",
                              OMLX_V41_PREFETCH_MODE="off", OMLX_HOTROUTE_PROFILE="off")
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
