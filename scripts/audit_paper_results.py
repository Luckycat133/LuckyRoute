#!/usr/bin/env python3
"""Recompute paper quantities from the archived live runs, entirely on CPU.

Run without arguments for JSON on stdout, --write to refresh the snapshot, or
--check to verify the checked-in snapshot. No model, network or GPU imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("benchmarks/results")
SNAPSHOT = RESULTS / "paper_audit.json"
DEEPSEEK = "DeepSeek-V4.1"
EXTERNAL = {"qwen4": "Qwen4-35B-A3B", "nano95": "NemoChonk-Nano-95B", "glm53": "GLM-5.3-Flash"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, *, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"Invalid measurement {value!r}")
    return value


def count(value):
    require(type(value) is int and value >= 0, f"Invalid count {value!r}")
    return value


def close(actual, archived, tolerance=0.00501):
    require(abs(number(actual) - number(archived)) <= tolerance,
            f"Computed {actual}, archived {archived}")


def live_manifest(run):
    manifest = run["manifest"]
    hardware = manifest["hardware"]
    require(hardware["model"] == "Mac14,14" and hardware["memsize_gb"] == 192
            and manifest["experiment"]["backend"] == "omlx", "Unexpected hardware or backend")
    return manifest


class Archive:
    """Read and hash the very same bytes. Keep private manifest fields out of the report."""

    def __init__(self, root):
        self.root = root
        self.hashes = {}
        self.documents = {}

    def read(self, path):
        if path not in self.documents:
            data = (self.root / path).read_bytes()
            self.hashes[path.as_posix()] = hashlib.sha256(data).hexdigest()
            self.documents[path] = json.loads(data)
        return self.documents[path]

    def result(self, stem, entry=None):
        path = RESULTS / (stem + ".json")
        doc = self.read(path)
        return (path.as_posix(), doc) if entry is None else (f"{path.as_posix()}#/{entry}", doc[entry])


def mcnemar(wins, losses):
    """Two-sided conditional test, including the no-discordance boundary."""
    n = count(wins) + count(losses)
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


@lru_cache(maxsize=256)
def _cp_upper(k, n):
    """Invert P[Bin(n,p) <= k] = 0.0125 with a monotone bisection."""
    if k == n:
        return 1.0
    coefficients = [math.log(math.comb(n, j)) for j in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(c + j * a + (n - j) * b) for j, c in enumerate(coefficients))
        if cdf > 0.0125:
            lo = p
        else:
            hi = p
    return hi


def cp_975(k, n):
    """Two-sided 97.5% Clopper-Pearson limits for a single event rate."""
    require(count(k) <= count(n) and n > 0, "Invalid binomial sample")
    return 1 - _cp_upper(n - k, n), _cp_upper(k, n)


def paired_counts(n, baseline, candidate, wins, losses):
    """The change in pass rate is P(win) - P(loss) on the same questions."""
    require(count(baseline) - count(losses) == count(candidate) - count(wins) >= 0
            and baseline + wins <= count(n), "Inconsistent paired counts")
    wl, wu = cp_975(wins, n)
    ll, lu = cp_975(losses, n)
    return {
        "n": n, "baseline_passed": baseline, "candidate_passed": candidate,
        "wins": wins, "losses": losses, "both_passed": baseline - losses,
        "both_failed": n - baseline - wins,
        "delta_pp": round(100 * (wins - losses) / n, 8),
        "bonferroni_cp95_pp": [round(100 * (wl - lu), 8), round(100 * (wu - ll), 8)],
        "mcnemar_two_sided_p": mcnemar(wins, losses),
    }


def _outcomes(score):
    n = count(score["total"])
    if "cases" in score:
        cases = score["cases"]
        ids = [c["id"] for c in cases]
        require(len(set(ids)) == n and all(c["finish_reason"] in ("stop", "length") for c in cases),
                "Invalid retrieval cases")
        values = [c["passed"] for c in cases]
        truncated = sum(c["finish_reason"] == "length" for c in cases)
    else:
        values, truncated = score["outcomes"], count(score["truncated"])
    require(isinstance(values, list) and len(values) == n and all(type(v) is bool for v in values)
            and sum(values) == count(score["passed"]) and truncated <= n,
            "Item outcomes do not match archived counts")
    if "by_level" in score:
        levels = score["by_level"]
        require(set(levels) == {f"L{i}" for i in range(1, 6)}
                and all(r["total"] == 20 and count(r["passed"]) <= 20 for r in levels.values())
                and sum(r["passed"] for r in levels.values()) == score["passed"],
                "Inconsistent stratified sample")
    return values, truncated


def paired_task(base, candidate, drop=0):
    b, bt = _outcomes(base)
    c, ct = _outcomes(candidate)
    require(len(b) == len(c) > count(drop), "Incompatible paired lengths")
    require(("cases" in base) == ("cases" in candidate), "Inconsistent item identifiers")
    identity = {}
    if "cases" in base:
        def keys(record):
            return [(r["id"], count(r["prompt_tok"])) for r in record["cases"]]
        require(keys(base) == keys(candidate), "Inconsistent retrieval IDs or lengths")
        identity["case_prompt_tokens"] = dict(keys(base)[drop:])
        identity["truncated_cases"] = {
            side: [r["id"] for r in record["cases"][drop:] if r["finish_reason"] == "length"]
            for side, record in (("baseline", base), ("candidate", candidate))
        }
    wins = [i for i in range(drop, len(b)) if c[i] and not b[i]]
    losses = [i for i in range(drop, len(b)) if b[i] and not c[i]]
    return {
        **identity, **paired_counts(len(b) - drop, sum(b[drop:]), sum(c[drop:]), len(wins), len(losses)),
        "win_indices": wins, "loss_indices": losses,
        "truncated": None if drop else {"baseline": bt, "candidate": ct},
    }


def quality_pair(base, candidate, sizes, *, external=False, cross_weights=False):
    src_b, b = base
    src_c, c = candidate
    mb, mc = live_manifest(b), live_manifest(c)
    require(all(m["abliteration_steer_enabled"] is False for m in (mb, mc)), "Unexpected steering")
    require(cross_weights or mb["experiment"]["model_id"] == mc["experiment"]["model_id"],
            "Different model checkpoints")
    require(mb["experiment"]["hotroute_profile"] == "off"
            and mc["experiment"]["hotroute_profile"] != "off", "Quality arms are reversed or inactive")
    require(set(b["scores"]) == set(c["scores"]) == set(sizes), "Unexpected task inventory")
    tasks = {}
    for task, n in sizes.items():
        args = b["scores"][task], c["scores"][task]
        row = paired_task(*args)
        require(row["n"] == n, f"Unexpected sample size for {task}")
        if task != "niah":
            row["archived_mean_tps"] = {
                side: number(record["mean_tps"]) for side, record in zip(("baseline", "candidate"), args)
            }
        if external:
            row["exclude_first_six"] = paired_task(*args, drop=6)
        tasks[task] = row
    fb, fc = mb["code_fingerprints"], mc["code_fingerprints"]
    return {
        "baseline_source": src_b, "candidate_source": src_c,
        "baseline_timestamp": mb["timestamp"], "candidate_timestamp": mc["timestamp"],
        "changed_fingerprints": sorted(k for k in fb.keys() | fc.keys() if fb.get(k) != fc.get(k)),
        "tasks": tasks,
    }


def quality(archive):
    read = archive.result
    core = {"humaneval": 164, "gsm8k": 100, "niah": 4}
    extra = {"mbpp_plus": 100, "math500": 100}
    base = read("quality_E0_stock")
    full_core = quality_pair(base, read("quality_E16b_hyst_d7"), core)
    full_extra = read("quality_E16b_hyst_d7_topvenue_ds")
    full_more = quality_pair(read("quality_E0_stock_topvenue_ds"), full_extra, extra)
    rows = [*full_core["tasks"].values(), *full_more["tasks"].values()]
    pooled = paired_counts(*(sum(row[k] for row in rows)
                             for k in ("n", "baseline_passed", "candidate_passed", "wins", "losses")))
    pooled["truncated"] = {arm: sum(row["truncated"][arm] for row in rows)
                           for arm in ("baseline", "candidate")}
    pooled["composition"] = {**core, **extra}
    require(pooled["n"] == 468, "Incomplete DeepSeek-V4.1 pool")

    both = {"humaneval": 40, "gsm8k": 40}
    split = Path("artifacts/external_eval_splits.json")
    indices = archive.read(split)
    require(indices["calib_indices"] == "0..39", "Reassess historical calibration overlap")
    qwen = "quality_summary_20261225_153830"
    external = {
        EXTERNAL["qwen4"]: [
            quality_pair(read(qwen, "M2_qwen4_off"), read(qwen, "M2_qwen4_lucky"), both, external=True),
            quality_pair(read("quality_M2_qwen4_off"), read("quality_M2_qwen4_lucky"),
                         {"humaneval": 40}, external=True),
        ]
    }
    for model, prefix in (("glm53", "m2ultra_glm53_quality_40_M1_glm53"), ("nano95", "quality_M3_nano_r48")):
        external[EXTERNAL[model]] = [quality_pair(read(prefix + "_off"), read(prefix + "_lucky"),
                                                 both, external=True)]
    return {
        "method": [
            "Candidate minus baseline. Zero-based indices assume identical task order. Only retrieval cases store IDs.",
            "Win and loss events each get a two-sided 97.5% Clopper-Pearson interval. Subtract opposite endpoints "
            "for a conservative 95% interval in percentage points.",
            "Exact McNemar conditions on discordances. Intervals assume iid item pairs within a row. No "
            "adjustment across rows or models. Lack of significance does not establish equivalence.",
            "The pool is descriptive across heterogeneous tasks and runs. The first three full-policy tasks have "
            "different archived code fingerprints between arms.",
            "Only retrieval cases have individual stop reasons. For other tasks the archive reports aggregate "
            "truncation counts and mean TPS. Neither can be reconstructed for a subset.",
            "Qwen4-35B-A3B includes an earlier joint run and a separate HumanEval repeat. Do not pool repeated questions.",
        ],
        "overlap": {
            "source": split.as_posix(), "calibration_indices": indices["calib_indices"],
            "split_eval_indices": indices["eval_indices"],
            "caveat": "The quality harness takes the first 40 items, also in the historical calibration text "
                      "with answers. The separate evaluation split does not establish disjoint quality tests. "
                      "Dropping six items per task is a post-hoc sensitivity analysis for a truncated calibration "
                      "prefix. Actual overlap depends on the tokenizer and calibration run.",
        },
        DEEPSEEK: {
            "full": [full_core, full_more], "full_pool": pooled,
            "balanced": quality_pair(base, read("quality_E13_lucky_pareto"), core),
            "trellis_to_full": quality_pair(read("quality_B1_ds_oq2h_omlx_topvenue_oq2h"),
                                            full_extra, extra, cross_weights=True),
        },
        "external": external,
    }


def repeats(tier, expected, *, cached=False):
    """Tier-level traffic is the last sample. Recompute all means from requests."""
    records = tier["repeats"]
    require(len(records) == expected, "Unexpected repeat count")
    tokens = count(records[0]["prompt_tok"])
    for row in records:
        require(row["tps_source"] == "server_log" and number(row["server_tps"]) > 0
                and row["prompt_tok"] == tokens and row["completion_tokens"] == row["output_tok"] == 320,
                "Unmatched prompt length, output length or TPS source")
        if cached:
            require(row["cache_source"] == "paged" and row["prompt_tokens"] == tokens
                    and count(row["cached_tokens"]) + count(row["suffix_tokens"]) == tokens,
                    "Inconsistent prompt cache accounting")
    tps = [r["server_tps"] for r in records]
    close(fmean(tps), tier["server_tps"])
    result = {"prompt_tokens": tokens, "server_tps": tps,
              "logical_read_mb": [number(r["ssd_mb"]) for r in records]}
    if cached:
        result.update({
            "cached_tokens": [r["cached_tokens"] for r in records],
            "suffix_tokens": [r["suffix_tokens"] for r in records],
            "mean_server_tps": round(fmean(tps), 6),
            "mean_expert_hit_pct": round(fmean(number(r["moe_hit_pct"]) for r in records), 6),
            "prime_pair_wall_s": number(tier["prime_s"]),
        })
    return result


def warm_run(run):
    tiers, manifest = run["tiers"], live_manifest(run)
    n = len(tiers["coding_warm_1"]["repeats"])
    require(n in (2, 3), "Unexpected warm schedule")
    prompts = [repeats(tiers[f"coding_warm_{i}"], n) for i in (1, 2)]
    tps = fmean(x for prompt in prompts for x in prompt["server_tps"])
    reads = fmean(x for prompt in prompts for x in prompt["logical_read_mb"])
    close(tps, tiers["coding_warm_mean_tps"])
    return {
        "timestamp": manifest["timestamp"], "plugin_sha16": manifest["code_fingerprints"]["omlx_plugin_sha16"],
        "wired_limit_mb": manifest["hardware"]["iogpu_wired_limit_mb"],
        "resident_fraction": manifest["experiment"].get("resident_fraction"),
        "prompts": prompts, "mean_server_tps": round(tps, 6), "mean_logical_read_mb": round(reads, 6),
    }


def warm_comparison(base, candidate):
    def signature(run):
        return [(p["prompt_tokens"], len(p["server_tps"])) for p in run["prompts"]]
    require(signature(base) == signature(candidate), "Warm request schedules differ between arms")
    def mean(run, key):
        return fmean(x for p in run["prompts"] for x in p[key])
    b, c = mean(base, "logical_read_mb"), mean(candidate, "logical_read_mb")
    return {
        "tps_ratio": round(mean(candidate, "server_tps") / mean(base, "server_tps"), 6),
        "logical_read_baseline_over_candidate": round(b / c, 6) if c else None,
    }


def warm_speed(archive):
    # Keep the original batches. Standalone files are snapshots overwritten by later runs.
    native = "E0_stock"
    groups = {
        "044716": [("S0_stock_omlx_off", "S0_stock_omlx_lucky"),
                   (native, "E15_head0_only", "E10_joint_fast_v2", "E13_lucky_pareto", "E14_lucky_speed")],
        "162515": [(native, "E13_lucky_pareto", "E16b_hyst_d7", "B1_ds_oq2h_omlx")],
        "195504": [("B1_ds_oq2h_omlx",)],
    }
    for stamp in ("144735", "152232"):
        groups[stamp] = [(prefix + "_off", prefix + "_lucky")
                         for prefix in ("M2_qwen4", "M3_nano_r48", "M3_nano_r72", "M1_glm53")]
    groups["152232"][-1] += ("M1_glm53_speed",)
    # The two additional tuning batches do not contain the lossless baseline.
    for stamp in ("131352", "135916"):
        _, records = archive.result("speed_summary_20261225_" + stamp)
        groups[stamp] = [(k,) for k in records]

    batches = {}
    for stamp, blocks in sorted(groups.items()):
        source, records = archive.result("speed_summary_20261225_" + stamp)
        require(set(records) == {k for block in blocks for k in block}, "Unexpected speed batch inventory")
        batch = {}
        for block in blocks:
            for key in block:
                run = warm_run(records[key])
                mirror, snapshot = archive.result("speed_" + key)
                if snapshot == records[key]:
                    run["standalone_copy"] = mirror
                if key != block[0]:
                    run["baseline_entry"] = block[0]
                    run.update(warm_comparison(batch[block[0]], run))
                batch[key] = run
        batches[source] = batch
    return {
        "method": [
            "Two coding prompts in harness order, 320 generated tokens per request. Match tier, prompt length and "
            "repeat count within each batch. Prompt hashes are absent.",
            "Arithmetic means over all repetitions, including the first. Repeats share cache state. "
            "TPS comes from server logs. Logical read preserves the archived ssd_mb counter. For the primary checkpoint the engine divides fetched bytes by 1,000,000. "
            "The archive lacks physical device traffic measurements.",
            "Standalone copies are aliases, never extra repetitions. Unpaired batches have no within-batch "
            "baseline. Configuration and plugin revisions differ across batches.",
            "The last standalone trellis run has a different wired setting. Its notes specify stock oMLX 0.8.9 "
            "while the manifest version field says 0.8.6. The earlier trellis run is retained separately.",
        ],
        "batches": batches,
    }


def long_context(archive):
    first, multi = archive.result("m2ultra_speedbench_1m_20261227_161021")
    second, retry = archive.result("m2ultra_speedbench_1m_tier_20261227_171810")
    arms = {"baseline": "E0_stock", "balanced": "E13_lucky_pareto"}
    failures = {}
    for label, key in arms.items():
        live_manifest(multi[key])
        live_manifest(retry[key])
        original = multi[key]["tiers"]["ctx_1m_cached"]
        require(original["status"] == "failed" and "400" in original["error"],
                "Reassess the original longest tier")
        failures[label] = "HTTP 400"
    rows = []
    for tier in ("16k", "32k", "64k", "128k", "256k", "512k", "1m"):
        source, batch = (second, retry) if tier == "1m" else (first, multi)
        row = {"nominal": tier, "source": source}
        for label, key in arms.items():
            data = batch[key]["tiers"][f"ctx_{tier}_cached"]
            require(data["status"] == "ok", f"Missing {tier} context run")
            row[label] = repeats(data, 3, cached=True)
        require(row["baseline"]["prompt_tokens"] == row["balanced"]["prompt_tokens"],
                "Unmatched long context lengths")
        rows.append(row)
    return {
        "model": DEEPSEEK, "source_entries": arms, "first_batch_longest": failures, "tiers": rows,
        "cold_full_prefill_s": None,
        "method": "Six original tiers plus one separate retry. Each measured request generated 320 tokens. Paged prefix "
                  "hits are distinct from expert hits. Suffix length is new prompt work. The two priming requests have "
                  "only a combined wall time, with no isolated cold prefill or per-prime cache counts.",
    }


def multiturn(archive):
    source, data = archive.result("multiturn_agent_12turn_m2ultra")
    modes = {}
    for name, run in data["modes"].items():
        turns, summary = run["turns"], run["summary"]
        require([t["turn"] for t in turns] == list(range(1, 13)), "Expected twelve ordered turns")
        outputs = [count(t["completion_tokens"]) for t in turns]
        prompts = [count(t["prompt_tokens"]) for t in turns]
        require(outputs == [t["server_tokens"] for t in turns]
                and sum(outputs) == summary["total_completion_tokens"]
                and max(prompts) == summary["peak_prompt_tokens"], "Session token counts disagree")
        elapsed = number(summary["total_session_wall_s"])
        requests = math.fsum(number(t["total_s"]) for t in turns)
        require(elapsed >= requests > 0, "Invalid session time")
        rate = fmean(number(t["server_tok_s"]) for t in turns)
        ttft = fmean(number(t["ttft_ms"]) for t in turns)
        reads_mb = math.fsum(number(t["ssd_mb_read"]) for t in turns)
        close(rate, summary["mean_decode_tps"])
        close(ttft, summary["mean_ttft_ms"])
        # Preserve the historical checksum, whose summary divided decimal MB
        # by 1024. Publish corrected decimal GB from the original counters.
        close(reads_mb / 1024, summary["total_ssd_gb_read"], 0.000051)
        close(sum(outputs) / elapsed, summary["effective_session_tps"])
        modes[name] = {
            "prompt_tokens": prompts, "output_tokens": outputs, "total_output_tokens": sum(outputs),
            "session_wall_s": elapsed, "sum_turn_s": round(requests, 3),
            "outside_turn_s": round(elapsed - requests, 3),
            "mean_ttft_s": round(ttft / 1000, 6), "mean_decode_tps": round(rate, 6),
            "session_tps": round(sum(outputs) / elapsed, 6), "logical_read_gb": round(reads_mb / 1000, 6),
        }
    require(len(modes) == 5, "Unexpected multiturn inventory")
    return {
        "model": DEEPSEEK, "source": source, "modes": modes,
        "method": "One 12-turn trajectory per mode. Later prompts contain each mode's own outputs. Session time "
                  "includes server readiness, harness waits and shutdown. Mean decode TPS averages the twelve server "
                  "rates. Session TPS uses all outputs and the full elapsed time. Logical GB sums per-request decimal MB divided by 1000. The legacy aggregate used a divisor of 1024.",
    }


def ppl_row(row, base_ppl, *, require_kl=True, sweep_point=False):
    """Check rounded aggregates. Token log probabilities were not archived."""
    ppl = number(row["ppl"], minimum=1)
    if not sweep_point:
        require(row["tokens_evaluated"] == 2048 and row["chunks"] == 4, "Unexpected scoring window")
        close(ppl, math.exp(number(row["mean_nll"])), 0.00006)
    delta = 100 * (ppl / base_ppl - 1)
    archived = row.get("delta_ppl_pct", row.get("delta_ppl_pct_vs_fp4"))
    if archived is not None:
        require(abs(delta - archived) <= 0.00051, "Inconsistent PPL delta")
    result = {
        "ppl": ppl, "delta_ppl_pct": round(delta, 6),
        "kl_exact_to_candidate_nats": number(row["kl_mean"]) if require_kl else None,
        "top1_agreement_pct": row.get("top1_agree_pct"), "top5_agreement_pct": row.get("top5_agree_pct"),
    }
    if "offload_stats" in row:
        counters = row["offload_stats"]
        hits, misses = count(counters["delta_hits"]), count(counters["delta_misses"])
        require(hits + misses > 0, "Empty offload counters")
        close(100 * hits / (hits + misses), counters["hit_rate_pct"])
        result["offload_miss_pct"] = round(100 * misses / (hits + misses), 6)
    elif "cold_miss_rate_pct" in row or "cold_miss_rate" in row:
        pct = row["cold_miss_rate_pct"] if "cold_miss_rate_pct" in row else 100 * row["cold_miss_rate"]
        require(number(pct) <= 100, "Invalid mask miss rate")
        result["mask_miss_pct"] = round(pct, 6)
    return result


def perplexity(archive):
    live_source, live = archive.result("live_ppl_convexity_m2ultra")
    multi_source, multi = archive.result("multimodel_wikitext2_ppl_verified")
    cold_source, cold = archive.result("wikitext2_ppl_fp4")
    trellis_source, trellis = archive.result("wikitext2_ppl_oq2h")
    require((live["n_chunks"], live["chunk_len"]) == (multi["chunks"], multi["chunk_tokens"]) == (4, 512),
            "Unexpected PPL protocol")
    require(live["benchmark"].startswith("Live GPU") and multi["resident_fraction"] == 0.48,
            "Unexpected scoring regime")
    require(set(multi["models"]) == set(EXTERNAL), "Unexpected external PPL models")
    uniform = live["modes"]["uniform_d040"]
    points = [r for r in live["sweep"] if r["delta"] == uniform["reused_from_sweep_delta"]]
    require(len(points) == 1 and all(points[0][k] == uniform[k] for k in ("ppl", "kl_mean", "cold_miss_rate")),
            "Uniform entry does not match its sweep source")

    def modes(data, exact="exact"):
        return {k: ppl_row(r, data[exact]["ppl"], require_kl=k != exact, sweep_point=k == "uniform_d040")
                for k, r in data.items()}

    require(len(trellis) == 1, "Unexpected trellis entries")
    return {
        "method": [
            "WikiText-2 teacher forcing, four chunks of 512 predictions. KL uses natural logs and the exact "
            "policy as teacher. Null denotes no KL record. Rounded zero is not a proof of identical logits or an "
            "active policy.",
            "Compare policies within each scoring run. Different tokenizers, masks and warmups preclude pooling. "
            "Aggregate JSON cannot verify token IDs, warmup lengths or per-token KL.",
            "Current DeepSeek-V4.1 code scores full chunks against routing masks. The sweep runner starts warmup "
            "at the last scored target index. The other runner uses validation text or a later test slice. Equal "
            "exact PPL does not imply equal mask misses.",
            "Current external runner uses offload counters and warms each mode on the first 128 scored inputs. "
            "Its default block length is four. Actual block length is absent from the archived JSON.",
            "The uniform policy reuses a sweep point. The separate trellis run has only PPL relative to native "
            "weights, without paired KL.",
        ],
        "predictions_per_model": 2048,
        "deepseek_sweep": {"source": live_source, "modes": modes(live["modes"])},
        "deepseek_other_masks": {"source": cold_source, "modes": modes(cold, "ExactBaseline")},
        "trellis": {"source": trellis_source,
                    **ppl_row(next(iter(trellis.values())), cold["ExactBaseline"]["ppl"], require_kl=False)},
        "external": {
            "source": multi_source, "resident_fraction": multi["resident_fraction"],
            "models": {EXTERNAL[k]: modes(v["modes"]) for k, v in multi["models"].items()},
        },
    }


def build_report(root=ROOT):
    archive = Archive(root)
    return {
        "scope": "CPU arithmetic over archived live M2 Ultra results. No new hardware measurements, "
                 "trace simulations or memory-tier emulations. File hashes identify the inputs. "
                 "They cannot authenticate the original experiments.",
        "quality": quality(archive), "warm_speed": warm_speed(archive),
        "multiturn": multiturn(archive), "long_context": long_context(archive),
        "perplexity": perplexity(archive), "source_sha256": archive.hashes,
    }


def render(report):
    return json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Regenerate the repository snapshot")
    group.add_argument("--check", action="store_true", help="Fail on source drift or a stale snapshot")
    args = parser.parse_args(argv)
    snapshot = ROOT / SNAPSHOT
    try:
        report = build_report()
        data = render(report).encode("utf-8")
        if args.write:
            snapshot.write_bytes(data)
        elif args.check:
            require(snapshot.read_bytes() == data, f"{SNAPSHOT} is stale. Review the inputs before --write.")
        else:
            sys.stdout.write(data.decode("utf-8"))
            return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Audit failed. {exc}", file=sys.stderr)
        return 1
    print(f"{SNAPSHOT} {'updated' if args.write else 'verified'} against {len(report['source_sha256'])} archived inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
