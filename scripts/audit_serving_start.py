#!/usr/bin/env python3
"""Verify hot-start inputs and summarize repeated excluded warm-ups.

Each controlled process receives a fresh copy of the same training-only
ranking. Equal seed bytes do not imply equality of runtime cache state or
identical outputs. Actual warm-up counters are therefore checked separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.placement_transfer import rank_mask
from scripts.calibrate_numeric import TOP_K
from scripts import bench_numeric as numeric, bench_pin_serving as pin, summarize_numeric as audit

ARCHIVED_REPORTS = {
    "repeated": ("routing_state", 22),
    "arithmetic_first": ("numeric_half_0", 10),
    "arithmetic_second": ("numeric_half_1", 10),
    "arithmetic_groups": ("counterbalanced_live", 36),
    "programming": ("code_live", 36),
    "drafts": ("partition_tasks", 4),
    "priorities": (None, 3),
    "timed_eviction": ("ranked_serving", 36),
    "prior": ("prior_serving", 36),
    "slots": (None, 36),
    "forecast": (None, 36),
}

SUPPLEMENTAL_REPORTS = {
    "expanded_checks": ("code_checks_live", 36),
    "extended_budget": ("budget_live", 24),
    "switch": ("startup_serving", 36),
    "entry": ("entry_serving", 36),
    "entry_replay": ("entry_replay", 16),
    "renewal": ("renewal_serving", 24),
}

REPORTS = {**ARCHIVED_REPORTS, **SUPPLEMENTAL_REPORTS}

REQUIRED_VERSIONS = {
    "omlx": "0.8.6",
    "mlx": "0.32.5",
    "datasets": "5.2.0",
}

REQUIRED_HARDWARE = {
    "platform": "macOS-27.3.1-arm64-arm-64bit",
    "machine": "arm64",
    "python_version": "3.11.18",
    "cpu_brand": "Apple M2 Ultra",
    "memory_bytes": 206158430208,
    "logical_cores": 24,
}

REQUIRED_MODEL = "DeepSeek-V4.1"

ENGINE_SHA256 = {
    "decode_moe.py": "3ffba2228fbfc099b79c2314e81e0f96097886d7b5c45084304084ca27baec06",
    "moe_offload.py": "cdbcd8aa594f88673fdba24799031be3ac1fc76e09b245ab9f2ecb1bd70c4a29",
    "batch_generator.py": "ec8b4f90a780b6160eb9b76a54eef2b50a79ece85561364a1339ceaf3f56c26a",
    "mtp.py": "860ad22441cbead58b8a350205cee01eaeb1a55b5cf8f6ab74a7ba8e813505f2",
}

EXTRA_DIGEST_STUDIES = (
    "drafts",
    "priorities",
    "timed_eviction",
    "prior",
    "slots",
    "forecast",
)

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
)

REFERENCE_CHECKPOINT_SHA256 = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "model.safetensors.index.json": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
}


def signatures(rows):
    if not rows:
        raise ValueError("at least one excluded warm-up required")
    fields = ("prompt_tokens", "completion_tokens", "moe_hits", "moe_misses",
              "mtp_tokens", "mtp_cycles", "text_sha16")
    return dict(runs=len(rows), distinct=len({tuple(r[k] for k in fields) for r in rows}),
                stream_digests=len({r["text_sha16"] for r in rows}),
                miss_range=[min(r["moe_misses"] for r in rows), max(r["moe_misses"] for r in rows)])


def collect(groups, seed):
    proc = {}
    for name, data in groups.items():
        ref = data["manifest"]
        if (data["complete"] is not True or ref.get("hot_start_sha256") != seed
                or ref.get("hot_init") != numeric.HOT_INIT or ref.get("guard_tier") != numeric.GUARD
                or ref["sha256"].get(numeric.SERVING_PILOT.name) != numeric.digest(numeric.SERVING_PILOT.read_bytes())
                or ref["sha256"].get("bench_vnext_e2e.py") != numeric.digest(Path(numeric.bench.__file__).read_bytes())):
            raise ValueError(f"inconsistent initialization for {name}")
        entries = defaultdict(list)
        for run in data["runs"]:
            row = audit.check_start(run)
            entries[run["mode"]].append(row)
        proc[name] = {key: signatures(rows) for key, rows in entries.items()}
    repeated = [r for study in proc.values() for r in study.values() if r["runs"] > 1]
    return dict(arms=sum(len(d["runs"]) for d in groups.values()),
                repeated_groups=len(repeated), identical_groups=sum(x["distinct"] == 1 for x in repeated),
                excluded=proc)


def calibration():
    """Separate batched gate positions, generated tokens and membership changes."""
    blocks, tokens, meta = numeric.serving_pilot()
    old_blocks, old_tokens, _ = numeric.read_pilot()
    caps = numeric.profiles()["profiles"]["prefix"]["caps_050"]
    block_set, token_set, old_b, old_t = (
        rank_mask(table, caps) for table in (blocks, tokens, old_blocks, old_tokens))
    return dict(questions=len(meta["indices"]), tokens=meta["completions"],
                observed_positions=int(tokens[0].sum()) // TOP_K,
                distinct_block_requests=int(blocks.sum()), logical_slots=sum(caps),
                block_vs_token_replacements=int((block_set & ~token_set).sum()),
                block_replacements_from_previous=int((block_set & ~old_b).sum()),
                token_replacements_from_previous=int((token_set & ~old_t).sum()),
                token_count_l1=int(abs(tokens-old_tokens).sum()),
                block_count_l1=int(abs(blocks-old_blocks).sum()))


def check_host_fingerprints(groups):
    """Verify 0.8.6 host/engine/checkpoint fingerprints across archived studies."""
    expected_keys = set(ARCHIVED_REPORTS)
    actual_keys = set(groups)
    if actual_keys != expected_keys:
        raise ValueError(f"expected exact archived studies {sorted(expected_keys)}, got {sorted(actual_keys)}")

    extra_digest_processes = 0
    extra_digest_studies = []

    for name in ARCHIVED_REPORTS:
        data = groups[name]
        ref = data.get("manifest")
        if not isinstance(ref, dict):
            raise ValueError(f"missing manifest for {name}")
        if ref.get("model") != REQUIRED_MODEL:
            raise ValueError(f"model mismatch for {name}")
        versions = ref.get("versions") or {}
        for pkg, expected_ver in REQUIRED_VERSIONS.items():
            if versions.get(pkg) != expected_ver:
                raise ValueError(f"version mismatch for {name}.{pkg}")
        hardware = ref.get("hardware") or {}
        for hw_key, expected_val in REQUIRED_HARDWARE.items():
            if hardware.get(hw_key) != expected_val:
                raise ValueError(f"hardware mismatch for {name}.{hw_key}")

        sha = ref.get("sha256") or {}
        for ckpt in REQUIRED_CHECKPOINT_FILES:
            if sha.get(ckpt) != REFERENCE_CHECKPOINT_SHA256[ckpt]:
                raise ValueError(f"checkpoint digest mismatch for {name}.{ckpt}")
        for core in ("decode_moe.py", "moe_offload.py"):
            if sha.get(core) != ENGINE_SHA256[core]:
                raise ValueError(f"engine digest mismatch for {name}.{core}")

        has_batch = "batch_generator.py" in sha
        has_mtp = "mtp.py" in sha
        if has_batch != has_mtp:
            raise ValueError(f"partial extra engine digests for {name}")
        if name in EXTRA_DIGEST_STUDIES and not has_batch:
            raise ValueError(f"missing required extra engine digests for {name}")
        if has_batch:
            for extra in ("batch_generator.py", "mtp.py"):
                if sha.get(extra) != ENGINE_SHA256[extra]:
                    raise ValueError(f"engine digest mismatch for {name}.{extra}")
            extra_digest_studies.append(name)
            extra_digest_processes += len(data.get("runs", []))

    extra_digest_set = set(extra_digest_studies)
    return {
        "verified_studies": len(ARCHIVED_REPORTS),
        "model": REQUIRED_MODEL,
        "versions": dict(REQUIRED_VERSIONS),
        "hardware": dict(REQUIRED_HARDWARE),
        "engine_sha256": dict(ENGINE_SHA256),
        "checkpoint_sha256": dict(REFERENCE_CHECKPOINT_SHA256),
        "extra_digest_studies": extra_digest_studies,
        "extra_digest_processes": extra_digest_processes,
        "absent_extra_digest_studies": [n for n in ARCHIVED_REPORTS if n not in extra_digest_set],
    }


def summarize(directory, archive, forecast, priority=ROOT/"artifacts/victim_order.zip"):
    archives = {"slots": archive, "forecast": forecast, "priorities": priority}
    groups = {}
    for key, (stem, count) in ARCHIVED_REPORTS.items():
        data = json.loads((directory/(stem+".json")).read_bytes()) if stem else pin.read(archives[key])[0]
        if len(data["runs"]) != count:
            raise ValueError(f"unexpected number of servers for {key}")
        groups[key] = data
    host_check = check_host_fingerprints(groups)
    payload = numeric.bench.hot_start_payload()
    seed = numeric.digest(payload)
    return dict(hot_start_sha256=seed, hot_init=numeric.HOT_INIT,
                training_probe=calibration(),
                host_fingerprints=host_check,
                **collect(groups, seed), scope="Groups are within study and policy. Each half is a separate study. "
                "Warm-ups are excluded from all measured rates. Their fingerprints and counts do not certify "
                "physical identity of every slot or eliminate operating-system cache effects.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ROOT/"benchmarks/results")
    p.add_argument("--archive", type=Path, default=pin.OUTPUT)
    p.add_argument("--priority", type=Path, default=ROOT/"artifacts/victim_order.zip")
    p.add_argument("--forecast", type=Path, default=ROOT/"artifacts/forecast_serving.zip")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    payload = json.dumps(summarize(args.directory, args.archive, args.forecast, args.priority), indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

