#!/usr/bin/env python3
"""Validate and summarize Entry-serving history replay studies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_entry_replay as study, summarize_counterbalanced as paired
from scripts.summarize_entry import (
    EXPERTS,
    LAYERS,
    _entry_caps,
    _validate_entry_row,
)
from scripts.summarize_partition_tasks import geometry, matches

EXPECTED_ORDER = ("capture", "short", "replay", "replay_short")
REPLAY_SCOPE = (
    "Scope: descriptive post-prefill entry history replay diagnostic comparing "
    "capture vs replay_short contrasted with capture vs short, with replay vs capture "
    "as positive control. No p-values, no speed claims, no treating equal hashes as "
    "equal hidden states, raw text, or archive."
)


def _strip_used_sha256(entry_obj):
    if not isinstance(entry_obj, dict) or "used_sha256" not in entry_obj:
        raise ValueError("missing entry used_sha256")
    used = entry_obj["used_sha256"]
    if not isinstance(used, str) or not re.fullmatch(r"[0-9a-f]{64}", used):
        raise ValueError("invalid entry used_sha256")
    stripped = {k: v for k, v in entry_obj.items() if k != "used_sha256"}
    return stripped, used


def _validate_entry_with_used(holder, *, caps, label):
    raw_entry = holder.get(label)
    stripped, used = _strip_used_sha256(raw_entry)
    _validate_entry_row({"entry": stripped}, caps=caps)
    return stripped, used


def validate(data, plan, *, pilot=False, partial=False):
    if plan.get("dataset") != "GSM8K main train":
        raise ValueError("unexpected plan dataset")
    expected, payload = study.controls(plan, pilot)
    ref = json.loads(study.base.partition.OUTPUT.read_bytes())["manifest"]
    expected.update({k: ref[k] for k in ("hardware", "versions")})
    for key in (
        "batch_generator.py",
        "mtp.py",
        "decode_moe.py",
        "moe_offload.py",
        "tokenizer.json",
        "config.json",
        "model.safetensors.index.json",
    ):
        digest = ref["sha256"][key]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("missing server or model fingerprint")
        expected["sha256"][key] = digest

    todo = study.base.partition.counter.validate_progress(data, plan, expected)
    runs = data.get("runs", [])
    if not runs or (todo and not partial):
        raise ValueError("incomplete entry replay study")

    n_blocks = len(plan.get("blocks", []))
    group_size = len(EXPECTED_ORDER)
    if len(runs) % group_size != 0:
        raise ValueError("partial group detected in runs")
    if not partial and len(runs) != n_blocks * group_size:
        raise ValueError("incomplete entry replay groups")

    blocks = paired._rows(
        data,
        plan,
        arms_per_block=group_size,
        expected_dataset="GSM8K main train",
    )

    caps = _entry_caps(payload)
    seen_entries = {}
    cycles = {arm: [] for arm in EXPECTED_ORDER}
    entry_rows = {arm: {} for arm in EXPECTED_ORDER}
    used_rows = {arm: {} for arm in EXPECTED_ORDER}
    warmup_entries = {}

    for idx in range(0, len(runs), group_size):
        group = runs[idx : idx + group_size]
        modes = [r.get("mode") for r in group]
        if tuple(modes) != EXPECTED_ORDER:
            raise ValueError("invalid run order within group")
        group_blocks = {r.get("block") for r in group}
        if len(group_blocks) != 1:
            raise ValueError("inconsistent block index within group")
        block_id = next(iter(group_blocks))

        capture_warmup_actual = None
        capture_row_actual = {}

        for run in group:
            arm = run["mode"]
            warmup_entry, warmup_used = _validate_entry_with_used(
                run, caps=caps, label="warmup_entry"
            )
            warmup_actual = warmup_entry["sha256"]
            prompts = run.get("prompts", {})
            if not isinstance(prompts, dict) or not prompts:
                raise ValueError("missing run prompts")

            run_actual = {}
            run_used = {}
            for key, row in prompts.items():
                score = row.get("score", {})
                if (
                    not re.fullmatch(r"[0-9a-f]{64}", score.get("visible_sha256", ""))
                    or (score.get("truncated") and row.get("completion_tokens") != study.numeric.CAP)
                ):
                    raise ValueError("invalid fingerprint or termination")
                entry, used = _validate_entry_with_used(row, caps=caps, label="entry")
                actual = entry["sha256"]
                counts = (tuple(entry["occupied"]), tuple(entry["overlap"]))
                prior = seen_entries.get(actual)
                if prior is None:
                    seen_entries[actual] = counts
                elif prior != counts:
                    raise ValueError(f"entry digest collision with differing counts for item {key}")

                is_short = arm in ("short", "replay_short")
                cycles[arm].append(geometry(row, is_short))
                run_actual[key] = actual
                run_used[key] = used
                entry_rows[arm][key] = entry
                used_rows[arm][key] = used

            if arm in ("capture", "short"):
                if warmup_used != warmup_actual:
                    raise ValueError(f"{arm} warmup used_sha256 mismatch")
                for key, actual in run_actual.items():
                    if run_used[key] != actual:
                        raise ValueError(f"{arm} used_sha256 mismatch for item {key}")
                if arm == "capture":
                    capture_warmup_actual = warmup_actual
                    capture_row_actual = dict(run_actual)
            else:
                if warmup_used != capture_warmup_actual:
                    raise ValueError(f"{arm} warmup used_sha256 does not match capture")
                for key, used in run_used.items():
                    if used != capture_row_actual.get(key):
                        raise ValueError(f"{arm} used_sha256 does not match capture for item {key}")

            warmup_entries.setdefault(arm, []).append(
                {"block": block_id, "actual": warmup_actual, "used": warmup_used}
            )

    totals = {
        arm: {k: sum(x[k] for x in vals) for k in vals[0]}
        for arm, vals in cycles.items()
        if vals
    }
    return blocks, totals, entry_rows, used_rows, warmup_entries, caps


def _pair_comparison(data, arm_a, arm_b, plan):
    rows_a, rows_b = {}, {}
    used_a, used_b = {}, {}
    geom_a, geom_b = {}, {}

    for run in data["runs"]:
        mode = run["mode"]
        prompts = run["prompts"]
        if mode == arm_a:
            for k, row in prompts.items():
                rows_a[k] = row
                used_a[k] = row["entry"]["used_sha256"]
                geom_a[k] = geometry(row, mode in ("short", "replay_short"))
        elif mode == arm_b:
            for k, row in prompts.items():
                rows_b[k] = row
                used_b[k] = row["entry"]["used_sha256"]
                geom_b[k] = geometry(row, mode in ("short", "replay_short"))

    common = [k for k in rows_a if k in rows_b]
    if not common:
        return None

    match_totals = {}
    for k in common:
        flags = matches(rows_a[k], rows_b[k])
        for name, val in flags.items():
            match_totals[name] = match_totals.get(name, 0) + int(bool(val))

    physical_equal = sum(
        rows_a[k]["entry"]["sha256"] == rows_b[k]["entry"]["sha256"] for k in common
    )
    used_equal = sum(used_a[k] == used_b[k] for k in common)
    used_vs_physical_a = sum(used_a[k] == rows_a[k]["entry"]["sha256"] for k in common)
    used_vs_physical_b = sum(used_b[k] == rows_b[k]["entry"]["sha256"] for k in common)

    correct_a = sum(1 for k in common if rows_a[k]["score"].get("correct"))
    correct_b = sum(1 for k in common if rows_b[k]["score"].get("correct"))
    stopped_a = sum(1 for k in common if not rows_a[k]["score"].get("truncated"))
    stopped_b = sum(1 for k in common if not rows_b[k]["score"].get("truncated"))
    both_stopped = sum(
        1
        for k in common
        if not rows_a[k]["score"].get("truncated") and not rows_b[k]["score"].get("truncated")
    )
    stop_agreement = sum(
        1
        for k in common
        if bool(rows_a[k]["score"].get("truncated")) == bool(rows_b[k]["score"].get("truncated"))
    )
    correctness_agreement = sum(
        1
        for k in common
        if bool(rows_a[k]["score"].get("correct")) == bool(rows_b[k]["score"].get("correct"))
    )

    first_ids = {str(b["items"][0]["index"]) for b in plan.get("blocks", []) if b.get("items")}
    first_common = [k for k in common if k in first_ids]
    later_common = [k for k in common if k not in first_ids]

    def _split_stats(subset):
        if not subset:
            return None
        m_flags = [matches(rows_a[k], rows_b[k]) for k in subset]
        return {
            "count": len(subset),
            "matches": {name: sum(int(bool(f[name])) for f in m_flags) for name in m_flags[0]},
            "physical_entry_equal": sum(
                rows_a[k]["entry"]["sha256"] == rows_b[k]["entry"]["sha256"] for k in subset
            ),
            "used_entry_equal": sum(used_a[k] == used_b[k] for k in subset),
        }

    geom_delta = {
        metric: sum(geom_b[k][metric] - geom_a[k][metric] for k in common)
        for metric in next(iter(geom_a.values()))
    }

    return {
        "pair": f"{arm_a}_vs_{arm_b}",
        "count": len(common),
        "matches": match_totals,
        "physical_entry_equal": physical_equal,
        "used_entry_equal": used_equal,
        "used_equals_physical": {arm_a: used_vs_physical_a, arm_b: used_vs_physical_b},
        "correctness": {arm_a: correct_a, arm_b: correct_b, "agreement": correctness_agreement},
        "termination": {
            arm_a: stopped_a,
            arm_b: stopped_b,
            "both_stopped": both_stopped,
            "agreement": stop_agreement,
        },
        "splits": {"first": _split_stats(first_common), "later": _split_stats(later_common)},
        "geometry_delta": geom_delta,
    }


def _warmup_agreement(warmup_entries):
    out = {}
    for i, a in enumerate(EXPECTED_ORDER):
        for b in EXPECTED_ORDER[i + 1 :]:
            wa = warmup_entries.get(a, [])
            wb = warmup_entries.get(b, [])
            if not wa or not wb:
                continue
            n = min(len(wa), len(wb))
            out[f"{a}_vs_{b}"] = {
                "count": n,
                "actual_equal": sum(1 for k in range(n) if wa[k]["actual"] == wb[k]["actual"]),
                "used_equal": sum(1 for k in range(n) if wa[k]["used"] == wb[k]["used"]),
            }
    return out


def paired_matches(data):
    by_group = {}
    group_order = []
    for run in data.get("runs", []):
        gid = run.get("group", run.get("block"))
        if gid not in by_group:
            by_group[gid] = {}
            group_order.append(gid)
        by_group[gid][run["mode"]] = run.get("prompts", {})
    total = {"both": 0, "only_replay_short": 0, "only_short": 0, "neither": 0}
    groups = {}
    for gid in group_order:
        arms = by_group[gid]
        cap, short, rep = arms.get("capture", {}), arms.get("short", {}), arms.get("replay_short", {})
        counts = {"both": 0, "only_replay_short": 0, "only_short": 0, "neither": 0}
        for qid in cap:
            if qid not in short or qid not in rep:
                continue
            m_short = bool(matches(cap[qid], short[qid])["match"])
            m_rep = bool(matches(cap[qid], rep[qid])["match"])
            bucket = "both" if (m_short and m_rep) else "only_replay_short" if m_rep else "only_short" if m_short else "neither"
            counts[bucket] += 1
            total[bucket] += 1
        groups[str(gid)] = counts
    return {"total": total, "groups": groups}


def summarize(data, plan, *, partial=False, pilot=False):
    blocks, cycles, entry_rows, used_rows, warmup_entries, caps = validate(
        data, plan, pilot=pilot, partial=partial
    )
    progress = {
        "pilot": pilot,
        "complete": bool(data.get("complete")),
        "validated_runs": len(data.get("runs", [])),
        "layers": LAYERS,
        "experts": EXPERTS,
        "logical_resident_caps": caps,
    }
    if partial:
        return progress

    comparisons = {
        "capture_vs_replay_short": _pair_comparison(data, "capture", "replay_short", plan),
        "capture_vs_short": _pair_comparison(data, "capture", "short", plan),
        "positive_control_replay_vs_capture": _pair_comparison(data, "replay", "capture", plan),
        "replay_short_vs_short": _pair_comparison(data, "replay_short", "short", plan),
    }
    mask_agreement = {
        "warmup": _warmup_agreement(warmup_entries),
        "entry_rows": {
            pair_key: {
                "count": comp["count"],
                "physical_equal": comp["physical_entry_equal"],
                "used_equal": comp["used_entry_equal"],
                "used_equals_physical": comp["used_equals_physical"],
            }
            for pair_key, comp in comparisons.items()
            if comp is not None
        },
    }
    return {
        **progress,
        "primary": plan.get("primary", study.PRIMARY),
        "geometry_totals": cycles,
        "comparisons": comparisons,
        "paired_matches": paired_matches(data),
        "mask_agreement": mask_agreement,
        "n_blocks_indexed": len(blocks),
        "used_sha256_present": sum(len(v) for v in used_rows.values()),
        "entry_sha256_present": sum(len(v) for v in entry_rows.values()),
        "scope": REPLAY_SCOPE,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report = summarize(
        json.loads(args.input.read_text()),
        study.read_plan(pilot=args.pilot),
        partial=args.partial,
        pilot=args.pilot,
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
