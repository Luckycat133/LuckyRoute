#!/usr/bin/env python3
"""Deterministic fixed-order CPU replay for eviction quota and score-adjustment controls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import (
    eviction_controls as ec,
    eviction_forecast as fc,
    eviction_intervals as ei,
    interval_guard as ig,
    layer_quota as quota,
    physical_trace as pt,
    victim_order as vo,
)
from luckyroute._safety import atomic_write_text
from scripts import (
    audit_epochs,
    bench_forecast_serving as forecast_study,
    bench_pin_serving as training,
    bench_victim_order as victim_study,
    replay_eviction_duration as dur,
    replay_layer_quota as lq,
    summarize_pin_serving as audit,
)

LAYERS, LIMIT, BUDGET = 40, 16, 30
PREMIUM = fc.SCALE // 16
TRAIN_COUNT, TRAIN_REF = 96, 90414
EPOCHS_ARCHIVE = ROOT / "artifacts/epochs_epoch.npz"

# variant -> (adjustment_key, quota_key, directional_baseline)
VARIANT_SPECS: dict[str, tuple[Optional[str], Optional[str], Optional[str]]] = {
    "shared": (None, None, None),
    "wide": (None, "wide", "shared"),
    "realized": (None, "realized", "wide"),
    "cautious": (None, "cautious", "wide"),
    "transition_shared": ("transition", None, "shared"),
    "shuffled_shared": ("shuffled", None, "shared"),
    "prior_shared": ("prior", None, "shared"),
    "shuffled_prior_shared": ("shuffled_prior", None, "shared"),
    "transition_wide": ("transition", "wide", "wide"),
    "shuffled_wide": ("shuffled", "wide", "wide"),
}
VARIANTS = tuple(VARIANT_SPECS)

EXPECTED_COHORTS = {
    "forecast_serving": {
        "count": 72, "reference": 66603,
        "shared_saved": 893, "shared_adverse": 21,
        "wide_saved": 1006, "wide_adverse": 52,
    },
    "victim_order": {
        "count": 21, "reference": 20179,
        "shared_saved": 292, "shared_adverse": 10,
        "wide_saved": 348, "wide_adverse": 10,
    },
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _le_digest(arr: np.ndarray, dtype: str) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=dtype).tobytes()).hexdigest()


def _validate_quota(name: str, values: Any) -> list[int]:
    if not isinstance(values, (list, tuple)) or len(values) != LAYERS:
        raise ValueError(f"{name} quota must have length {LAYERS}")
    vec = [v for v in values if type(v) is int and 0 <= v <= LIMIT]
    if len(vec) != LAYERS or sum(vec) > BUDGET:
        raise ValueError(f"invalid {name} quota entries or sum > {BUDGET}")
    return vec


def verify_plans_and_disjointness() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    specs = (
        ("pin_serving", training, TRAIN_COUNT),
        ("forecast_serving", forecast_study, EXPECTED_COHORTS["forecast_serving"]["count"]),
        ("victim_order", victim_study, EXPECTED_COHORTS["victim_order"]["count"]),
    )
    plans: dict[str, dict[str, Any]] = {}
    plan_shas: dict[str, str] = {}
    prompt_sets: dict[str, set[str]] = {}
    index_sets: dict[str, set[int]] = {}
    for name, study, expected_count in specs:
        sha = _sha256_file(Path(study.PLAN))
        if sha != study.FROZEN:
            raise ValueError(f"{name} plan SHA mismatch: {sha} != {study.FROZEN}")
        plan = study.read_plan()
        main_items = [x for b in plan["blocks"] for x in b["items"]]
        all_items = main_items + list(plan["pilot"]["items"])
        prompts = {x["prompt_sha256"] for x in all_items}
        indices = {int(x["index"]) for x in all_items}
        if len(main_items) != expected_count or len(prompts) != len(all_items) or len(indices) != len(all_items):
            raise ValueError(f"invalid item counts or duplicate entries in {name} plan")
        plans[name], plan_shas[Path(study.PLAN).name] = plan, sha
        prompt_sets[name], index_sets[name] = prompts, indices
    names = tuple(plans)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            if prompt_sets[left] & prompt_sets[right] or index_sets[left] & index_sets[right]:
                raise ValueError(f"overlapping requests between {left} and {right}")
    return plans, plan_shas


def load_wide_quota(base_table_path: Path = lq.TABLE) -> list[int]:
    raw = json.loads(base_table_path.read_bytes())
    if (
        not isinstance(raw, dict)
        or raw.get("training") != training.FROZEN
        or raw.get("test") != forecast_study.FROZEN
        or not isinstance(raw.get("sources"), dict)
        or not isinstance(raw.get("quotas"), dict)
    ):
        raise ValueError(f"malformed quota table in {base_table_path}")
    for src in (Path(quota.__file__), Path(fc.__file__), Path(ei.__file__), Path(training.OUTPUT)):
        if raw["sources"].get(src.name) != _sha256_file(src):
            raise ValueError(f"source SHA mismatch for {src.name} against {base_table_path}")
    return _validate_quota("wide", raw["quotas"].get("wide"))


def _extract_streams(path: Path, hot: np.ndarray) -> tuple[list[np.ndarray], int, str]:
    streams: list[np.ndarray] = []

    def record(_name: str, calls: Any, mask: np.ndarray) -> None:
        if not np.array_equal(hot, mask):
            raise ValueError("different logical mask in calibration")
        demand = np.zeros((len(calls), *hot.shape), dtype=bool)
        for t, c in enumerate(calls):
            for layer in range(len(hot)):
                demand[t, layer, c.carry[:, layer, :]] = True
        streams.append(demand)

    audit_epochs.load(path, "epoch", inspect_calls=record)
    if len(streams) != 8:
        raise ValueError("expected eight calibration prompt sequences")
    hasher = hashlib.sha256()
    total_calls = 0
    for s in streams:
        total_calls += int(s.shape[0])
        hasher.update(np.asarray(s, dtype=np.bool_).tobytes())
    return streams, total_calls, hasher.hexdigest()


def fit_training_quotas(
    config: dict[str, Any], blocks: np.ndarray, original: np.ndarray
) -> tuple[dict[str, Any], dict[str, list[int]], str]:
    saved_sum = np.zeros((LAYERS, LIMIT + 1), dtype=np.int64)
    adverse_sum = np.zeros((LAYERS, LIMIT + 1), dtype=np.int64)
    ref_total = 0
    seen: set[str] = set()
    for key, calls in dur.ordinary(training.OUTPUT, training, config):
        k = str(key)
        if k in seen:
            raise ValueError(f"duplicate training request {k}")
        seen.add(k)
        q_saved, q_adverse = ec.quota_curves(calls, config, blocks, original, limit=LIMIT, premium=PREMIUM)
        if q_saved.shape != (LAYERS, LIMIT + 1) or q_adverse.shape != (LAYERS, LIMIT + 1):
            raise ValueError(f"unexpected quota curve shape for {k}")
        if np.any(q_saved[:, 0]) or np.any(q_adverse[:, 0]):
            raise ValueError(f"non-zero q=0 curve entry for training request {k}")
        saved_sum += q_saved
        adverse_sum += q_adverse
        ref_total += sum(int(e.counters[1]) for _, _, events in calls for e in events)
    if len(seen) != TRAIN_COUNT or ref_total != TRAIN_REF:
        raise ValueError(f"training mismatch: count={len(seen)}, reference={ref_total}")
    trained = {
        "realized": _validate_quota("realized", ec.allocate(saved_sum, adverse_sum, BUDGET, weight=0)),
        "cautious": _validate_quota("cautious", ec.allocate(saved_sum, adverse_sum, BUDGET, weight=1)),
    }
    curves_sha = _le_digest(np.concatenate([saved_sum, adverse_sum], axis=1), "<i8")
    summary = {
        "cohort": "pin_serving",
        "questions": len(seen),
        "reference": int(ref_total),
        "budget": BUDGET,
        "limit": LIMIT,
        "premium": PREMIUM,
        "proxy": "separable_single_layer_no_global_competition",
        "saved": saved_sum.tolist(),
        "adverse": adverse_sum.tolist(),
    }
    return summary, trained, curves_sha


def replay_question(
    calls: Any,
    config: dict[str, Any],
    blocks: np.ndarray,
    quotas: dict[str, list[int]],
    adjustments: dict[str, np.ndarray],
    original: np.ndarray,
) -> dict[str, Any]:
    caps = config["caps"]
    if not calls or len(calls[0][2]) != len(caps):
        raise ValueError("invalid call sequence")
    init = [e.initial for e in calls[0][2]]
    history = fc.History(blocks, config["hot"])
    guards = {name: ig.IntervalGuard(init, caps, LIMIT) for name in VARIANTS}
    stats = {
        name: {"misses": 0, "saved": 0, "favorable": 0, "adverse": 0, "opened": 0, "area": 0, "worst": 0, "peak": 0}
        for name in VARIANTS
    }
    reference = 0
    for _, _, events in calls:
        if len(events) != len(caps):
            raise ValueError("incomplete layer visit sequence")
        scores = original[history.buckets()].tolist()
        seen = np.zeros_like(blocks, dtype=bool)
        for l, e in enumerate(events):
            need, victims = set(e.ids), set(e.victims)
            seen[l, list(need)] = True
            ref_m = int(e.counters[1])
            reference += ref_m
            layer_prices: dict[Optional[str], list[int]] = {
                None: scores[l],
                "transition": ec.adjust(scores[l], adjustments["transition"], l, need),
                "shuffled": ec.adjust(scores[l], adjustments["shuffled"], l, need),
                "prior": ec.adjust(scores[l], adjustments["prior"], l, need),
                "shuffled_prior": ec.adjust(scores[l], adjustments["shuffled_prior"], l, need),
            }
            for name, (adj_key, quota_key, _) in VARIANT_SPECS.items():
                guard = guards[name]
                a, b = guard.caches(l)
                favorable, adverse = len(need & (a - b)), len(need & (b - a))
                prices = layer_prices[adj_key]
                if quota_key is not None:
                    prices = quota.restrict(a, b, need, victims, quotas[quota_key][l], prices, history.last[l])
                step = guard.visit(l, need, victims, values=prices, premium=PREMIUM)
                after, target = guard.caches(l)
                if (
                    step.reference_misses != ref_m
                    or (quota_key is not None and len(target - after) > quotas[quota_key][l])
                    or step.displaced + step.excess > LIMIT
                ):
                    raise ValueError(f"invariant violation for {name} at layer {l}")
                row = stats[name]
                row["misses"] += step.misses
                row["favorable"] += favorable
                row["adverse"] += adverse
                row["opened"] += step.new_displacements
                row["worst"] = max(row["worst"], step.excess)
                row["peak"] = max(row["peak"], step.displaced + step.excess)
                if l + 1 == len(caps):
                    row["area"] += step.displaced
        history.observe(seen)
    for name, row in stats.items():
        row["saved"] = reference - row["misses"]
        if (
            row["saved"] != row["favorable"] - row["adverse"]
            or not (0 <= row["worst"] <= row["peak"] <= LIMIT)
            or not (0 <= row["adverse"] <= row["opened"] <= row["area"] <= LIMIT * len(calls))
        ):
            raise ValueError(f"inconsistent savings or hole accounting for {name}")
    return {"reference": reference, **stats}


def ordinary_victim_order(
    plan: dict[str, Any], expected_config: dict[str, Any], expected_blocks: np.ndarray
) -> list[tuple[str, Any]]:
    data, traces = training.read(victim_study.OUTPUT)
    cfg = audit._manifest(data["manifest"], plan, False, experiment=victim_study)
    todo = training.partition.counter.validate_progress(data, plan, data["manifest"])
    if (
        not data["runs"]
        or todo
        or cfg["caps"] != expected_config["caps"]
        or not np.array_equal(cfg["hot"], expected_config["hot"])
        or not np.array_equal(victim_study.numeric.serving_pilot()[0], expected_blocks)
    ):
        raise ValueError("incomplete or mismatched victim_order archive")
    records: list[tuple[str, Any]] = []
    members: set[str] = set()
    for i, run in enumerate(data["runs"]):
        items = plan["blocks"][i]["items"]
        manifest = dict(data["manifest"], phase=i, items=items, order=["plain"])
        audit.numeric._check_half(
            dict(complete=True, manifest=manifest, runs=[run]), i, [it["index"] for it in items], expected_order=["plain"]
        )
        for it in items:
            key = str(it["index"])
            row = run["prompts"][key]
            path = training.member(i, "plain", key)
            rank_path = path + ".ranks"
            members.update((path, rank_path))
            raw_ranks = traces.get(rank_path)
            if not raw_ranks or victim_study.numeric.digest(raw_ranks) != row.get("ranks_sha256"):
                raise ValueError(f"invalid priority trace for victim_order:{key}")
            vo.decode(raw_ranks, row["mtp_cycles"], len(cfg["caps"]))
            checked = audit._request(traces.get(path), row, cfg, "plain", (), lambda _arm, calls, _cfg: calls)
            calls = checked["inspection"]
            if sum(int(e.counters[1]) for _, _, evs in calls for e in evs) != checked["stats"]["misses"]:
                raise ValueError(f"reference counter mismatch for victim_order:{key}")
            records.append((key, calls))
    if members != set(traces):
        raise ValueError("unmatched trace members in victim_order archive")
    return records


def summarize_cohort(
    records: Any,
    plan: dict[str, Any],
    cohort_name: str,
    config: dict[str, Any],
    blocks: np.ndarray,
    quotas: dict[str, list[int]],
    adjustments: dict[str, np.ndarray],
    original: np.ndarray,
) -> dict[str, Any]:
    expected = EXPECTED_COHORTS[cohort_name]
    expected_keys = [str(x["index"]) for group in plan["blocks"] for x in group["items"]]
    per_request: dict[str, dict[str, Any]] = {}
    for key, calls in records:
        k = str(key)
        if k in per_request:
            raise ValueError(f"duplicate {cohort_name} request {k}")
        per_request[k] = replay_question(calls, config, blocks, quotas, adjustments, original)
    if list(per_request) != expected_keys or len(per_request) != expected["count"]:
        raise ValueError(f"request sequence mismatch in {cohort_name}")
    ref_total = int(sum(rec["reference"] for rec in per_request.values()))
    fields_sum = ("misses", "saved", "favorable", "adverse", "opened", "area")
    totals: dict[str, dict[str, int]] = {}
    for name in VARIANTS:
        rows = [rec[name] for rec in per_request.values()]
        tot = {f: int(sum(r[f] for r in rows)) for f in fields_sum}
        tot["worst"], tot["peak"] = int(max(r["worst"] for r in rows)), int(max(r["peak"] for r in rows))
        if tot["saved"] != ref_total - tot["misses"] or tot["saved"] != tot["favorable"] - tot["adverse"]:
            raise ValueError(f"inconsistent cohort total for {cohort_name}:{name}")
        totals[name] = tot
    if (
        ref_total != expected["reference"]
        or totals["shared"]["saved"] != expected["shared_saved"]
        or totals["shared"]["adverse"] != expected["shared_adverse"]
        or totals["wide"]["saved"] != expected["wide_saved"]
        or totals["wide"]["adverse"] != expected["wide_adverse"]
    ):
        raise ValueError(f"baseline checkpoint mismatch in {cohort_name}")
    vs_shared: dict[str, dict[str, Any]] = {}
    vs_wide: dict[str, dict[str, Any]] = {}
    for name, (_, _, base) in VARIANT_SPECS.items():
        if base is None:
            continue
        changes = {k: rec[name]["misses"] - rec[base]["misses"] for k, rec in per_request.items()}
        block_deltas = [int(sum(changes[str(x["index"])] for x in group["items"])) for group in plan["blocks"]]
        delta_misses = int(sum(changes.values()))
        delta_saved = int(totals[name]["saved"] - totals[base]["saved"])
        fewer = int(sum(1 for v in changes.values() if v < 0))
        tied = int(sum(1 for v in changes.values() if v == 0))
        more = int(sum(1 for v in changes.values() if v > 0))
        if (
            sum(block_deltas) != delta_misses
            or delta_misses != totals[name]["misses"] - totals[base]["misses"]
            or delta_saved != -delta_misses
            or fewer + tied + more != len(per_request)
        ):
            raise ValueError(f"inconsistent directional contrast {name} vs {base} in {cohort_name}")
        entry = {
            "baseline": base,
            "delta_misses": delta_misses,
            "delta_saved": delta_saved,
            "delta_adverse": int(totals[name]["adverse"] - totals[base]["adverse"]),
            "per_block_deltas": block_deltas,
            "signs": {"fewer": fewer, "tied": tied, "more": more},
        }
        (vs_shared if base == "shared" else vs_wide)[name] = entry
    return {
        "questions": len(per_request),
        "blocks": len(plan["blocks"]),
        "limit": LIMIT,
        "premium": PREMIUM,
        "reference": ref_total,
        "totals": totals,
        "vs_shared": vs_shared,
        "vs_wide": vs_wide,
        "per_request": per_request,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    plans, plan_shas = verify_plans_and_disjointness()
    wide = load_wide_quota()
    _, _, payload = forecast_study.hooks.plan()
    config = training.config(payload)
    blocks = forecast_study.numeric.serving_pilot()[0]
    original = np.asarray(plans["forecast_serving"]["table"], dtype=np.int64)

    streams, cal_calls, stream_digest = _extract_streams(EPOCHS_ARCHIVE, config["hot"])
    fitted_table, _ = fc.fit(blocks, config["hot"], streams)
    if original.shape != (560,) or not np.array_equal(np.asarray(fitted_table, dtype=np.int64), original):
        raise ValueError("fitted forecast table does not match frozen plan table")

    adjustments = ec.fit_adjustments(streams)
    training_summary, trained_quotas, curves_sha = fit_training_quotas(config, blocks, original)
    quotas = {"wide": wide, **trained_quotas}

    cohorts = {
        "forecast_serving": summarize_cohort(
            dur.ordinary(forecast_study.OUTPUT, forecast_study, config),
            plans["forecast_serving"], "forecast_serving", config, blocks, quotas, adjustments, original,
        ),
        "victim_order": summarize_cohort(
            ordinary_victim_order(plans["victim_order"], config, blocks),
            plans["victim_order"], "victim_order", config, blocks, quotas, adjustments, original,
        ),
    }

    output = {
        "metadata": {
            "scope": (
                "Fixed-order deterministic CPU cache-miss simulation on recorded ordinary "
                "verifier trajectories; shared 560-cell forecast table, global interval "
                "limit 16, hole premium 64, local quota budget 30. Discrete miss and "
                "displacement counts only; no prefill or physical execution claims."
            ),
            "layers": LAYERS,
            "experts": int(blocks.shape[1]),
            "limit": LIMIT,
            "premium": PREMIUM,
            "budget": BUDGET,
            "calibration_streams": len(streams),
            "calibration_calls": cal_calls,
            "seeds": {"transition_shuffle": ec.SEED_TRANSITION, "prior_shuffle": ec.SEED_PRIOR},
            "quota_sums": {k: int(sum(v)) for k, v in quotas.items()},
            "sign_convention": {
                "delta_misses": "variant_misses - baseline_misses (<0 fewer misses, 0 tied, >0 more misses)",
                "delta_saved": "variant_saved - baseline_saved (= -delta_misses; >0 more misses saved)",
                "delta_adverse": "variant_adverse - baseline_adverse (<0 fewer adverse misses)",
                "per_block_deltas": "sum of delta_misses per plan block in fixed block order",
                "signs": "per-request counts for fewer (<0), tied (==0), and more (>0) misses",
            },
            "variant_specs": {
                name: {"adjustment": adj, "quota": q_key, "baseline": base}
                for name, (adj, q_key, base) in VARIANT_SPECS.items()
            },
        },
        "variants": list(VARIANTS),
        "quotas": quotas,
        "training": training_summary,
        "digests": {
            "forecast_table_int64_le": _le_digest(original, "<i8"),
            "calibration_streams_bool": stream_digest,
            "training_curves_int64_le": curves_sha,
            "adjustments_int16_le": {k: _le_digest(v, "<i2") for k, v in adjustments.items()},
        },
        "sources": {
            "archives": {
                "epochs_epoch.npz": _sha256_file(EPOCHS_ARCHIVE),
                "pin_serving.zip": _sha256_file(Path(training.OUTPUT)),
                "forecast_serving.zip": _sha256_file(Path(forecast_study.OUTPUT)),
                "victim_order.zip": _sha256_file(Path(victim_study.OUTPUT)),
                "layer_quota.json": _sha256_file(Path(lq.TABLE)),
            },
            "plans": plan_shas,
            "code": {
                "replay_eviction_controls.py": _sha256_file(Path(__file__)),
                "eviction_controls.py": _sha256_file(Path(ec.__file__)),
                "eviction_forecast.py": _sha256_file(Path(fc.__file__)),
                "eviction_intervals.py": _sha256_file(Path(ei.__file__)),
                "interval_guard.py": _sha256_file(Path(ig.__file__)),
                "layer_quota.py": _sha256_file(Path(quota.__file__)),
                "physical_trace.py": _sha256_file(Path(pt.__file__)),
                "victim_order.py": _sha256_file(Path(vo.__file__)),
            },
        },
        "cohorts": cohorts,
    }
    serialized = json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(serialized)
    else:
        atomic_write_text(args.out, serialized)


if __name__ == "__main__":
    main()
