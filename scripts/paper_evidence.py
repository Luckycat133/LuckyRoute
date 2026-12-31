#!/usr/bin/env python3
"""Produce the two manuscripts' shared numerical tables from checked reports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text

RESULTS = ROOT / "benchmarks/results"
DEST = ROOT / "docs/paper/evidence.tex"
LABEL = {"prior": "Cache-Prior", "reset": "Reset", "carry": "Carry",
         "unpenalized": "Original", "exact": "Original", "uniform": "Uniform",
         "single": "Layered", "prefix": "Prefix", "full": "Lookahead",
         "minimum": "Minimum", "budget": "Credit", "mass_guard": "Parallel",
         "mass": "Parallel", "paid": "Sequential", "paid_match": "Sequential (tight)",
         "uniform_recover": "Uniform + reuse", "uniform_match": "Uniform (mild)",
         "uniform_match_recover": "Mild + reuse", "mass_match": "Parallel (loose)",
         "max_rank": "Max Rank", "cache_prior": "Cache-Prior",
         "fixed_uniform": "Fixed uniform", "fixed_mass": "Fixed parallel",
         "fixed_token_mass": "Token parallel", "strong_adjusted": "Uniform (adjusted order)",
         "strong_ordered": "Uniform (key order)", "strong_recover": "Uniform + reuse",
         "cache_recover": "Cache-Prior + reuse"}


def report(key):
    return json.loads((RESULTS / f"{key}.json").read_text(encoding="utf-8"))


def macro(name, rows):
    if len({len(row) for row in rows}) > 1:
        raise ValueError(f"inconsistent row width in {name}")
    content = "\n".join(" & ".join(row) + r"\\" for row in rows)
    if not content:
        raise ValueError(f"empty table {name}")
    return "\\newcommand{\\" + name + "}{%\n" + content + "\n}"


def interval(bounds, digits=2):
    return "[" + ", ".join(f"{x:.{digits}f}" for x in bounds) + "]"


def placement():
    rows = []
    for key in ("block_placement", "block_placement_7040"):
        data = report(key)
        for width, w in data["by_width"].items():
            methods = w["policies"]
            tok, block = (methods[k]["external"]["cold_union"] for k in ("global_token", "global_block"))
            a, b = (methods[k]["val_prefill"]["cold_union"] for k in ("global_token", "global_block"))
            rows.append([f"{data['budget']['slots']:,}", width, f"{a:,}", f"{b:,}",
                         f"{tok:,}", f"{block:,}", f"{100 * (block / tok - 1):+.2f}"])
    return macro("PlacementRows", rows)


def fixed_inputs():
    replay = report("verification_independent")
    oracle, paid = report("verification_oracle"), report("paid_primary")
    if not (replay["keys_and_masks_sha256"] == oracle["keys_and_masks_sha256"] == paid["keys_and_masks_sha256"]):
        raise ValueError("different gate inputs")
    mixture = report("mixture_oracle")
    counts = mixture["counts"]
    if (mixture["keys_and_masks_sha256"] != replay["keys_and_masks_sha256"]
            or counts["unresolved"] or counts["lower"] != counts["feasible"]
            or counts["sequential"] != paid["widths"]["8"]["paid_union"]
            or counts["parallel"] != paid["widths"]["8"]["parallel_union"]):
        raise ValueError("inconsistent mixture oracle")
    bounds, savings, fixed = [], [], []
    for w, m in oracle["widths"].items():
        p, raw = paid["widths"][w], replay["widths"][w]
        if (m["unresolved"] or m["offline_upper"] != m["offline_lower"] or
                p["parallel_union"] != raw["mass_guard"]["cold_union"] or
                raw["prefix"]["necessary_cold"] != m["necessary"]):
            raise ValueError("uncertified fixed-key numbers")
        bounds.append([w, f"{raw['prefix']['cold_union']:,}", f"{m['necessary']:,}",
                       f"{m['offline_lower']:,}", f"{m['causal']:,}", f"{m['causal']-m['offline_upper']:,}"])
        savings.append([w, f"{p['parallel_union']:,}", f"{p['paid_union']:,}",
                        f"{100*(1-p['paid_union']/p['parallel_union']):.2f}",
                        f"{p['parallel_mean_tv']:.3f}", f"{p['paid_mean_tv']:.3f}"])
    n = replay["layers"] * replay["positions"]
    for name in ("unpenalized", "uniform", "single", "prefix", "full", "minimum", "budget", "mass_guard"):
        m = replay["widths"]["8"][name]
        fixed.append([LABEL[name], f"{m['cold_union']:,}", f"{m['cold_assignments']:,}",
                      f"{m['key_regret']/n:.3f}", f"{100*m['exact_agreement']/n:.1f}"])
    return [macro("CertificateRows", bounds), macro("PaidRows", savings), macro("ReplayRows", fixed)]


def quality_rows(data, methods, prefix=""):
    rows = []
    for key in methods:
        d = data[prefix + key]
        rows.append([LABEL[key], f"{d['cold_union']:,}", f"{d['ppl']:.3f}",
                     f"{d['relative_ppl_pct']:+.2f}" if key != "exact" else "---",
                     f"{d['kl']:.3f}", f"{100*d['top1_agreement']:.1f}"])
    return rows


def teacher_forcing():
    full = report("quality_summary")
    p, m = (full[k]["aggregates"] for k in ("primary", "matched"))
    rows = quality_rows(p, ("exact", "uniform", "single", "prefix", "mass_guard"))
    matched = quality_rows(m, ("exact", "uniform", "uniform_recover", "mass_match",
                               "uniform_match", "uniform_match_recover", "mass_guard"))
    reference = quality_rows(full["reference"]["aggregates"],
                             ("exact", "max_rank", "cache_prior", "uniform_match_recover",
                              "mass_guard", "paid", "paid_match"))
    local = []
    for group, label in [("", "Source"), ("token_", "Local tokens"), ("block_", "Local blocks")]:
        for row in quality_rows(m, ["uniform", "mass_guard"], prefix=group):
            local.append([label, *row])
    return [macro("PrimaryRows", rows), macro("MatchedRows", matched), macro("LocalRows", local),
            macro("ReferenceRows", reference),
            macro("LocalControlRows", quality_rows(m, ("uniform_recover", "single", "prefix"), "block_"))]


def recovery_controls():
    data = report("priced_quality_summary")
    if data["positions"] != 8192 or data["native_checks"] != 640:
        raise ValueError("incomplete order controls")
    names = ("exact", "strong_adjusted", "strong_ordered", "strong_recover", "cache_prior", "cache_recover")
    pairs = []
    for cand, base in (("strong_ordered", "strong_adjusted"), ("strong_recover", "strong_ordered"),
                       ("strong_recover", "strong_adjusted"), ("cache_recover", "cache_prior")):
        p = data["comparisons"][f"{cand}_vs_{base}"]
        pairs.append([LABEL[cand], LABEL[base], f"{100*(p['cold_union_ratio']-1):+.2f}",
                      f"{p['rel_ppl_pct']:+.2f}", interval(p["rel_ppl_pct_ci95"]),
                      f"{p['kl_diff']:+.4f}", interval(p["kl_diff_ci95"], 4)])
    return [macro("RecoveryRows", quality_rows(data["scores"], names)), macro("RecoveryPairs", pairs)]


FAMILIES = ("Qwen4-35B-A3B", "NemoChonk-Nano-95B", "GLM-5.3-Flash")
FAMILY_MODES = {
    "exact": "Original", "uniform": "Uniform", "uniform_recover": "Uniform + reuse",
    "parallel_first": "First pass", "parallel": "Parallel", "paid": "Sequential",
    "sorted_frequency": "Frequency",
}


def family_tables():
    models = report("family_quality_summary")["models"]
    if set(models) != set(FAMILIES):
        raise ValueError("incomplete family study")
    effects, controls, methods = [], [], []
    for name in FAMILIES:
        record = models[name]
        if record["native_forward_matches"] != 20 or set(record["aggregates"]) != set(FAMILY_MODES):
            raise ValueError("incomplete native or intervention coverage")
        by_pair = {(v["candidate"], v["control"]): v for v in record["comparisons"]}
        row = [name]
        for pair in (("uniform_recover", "uniform"), ("parallel", "parallel_first"), ("paid", "parallel")):
            value = by_pair[pair]
            row.extend([f"{100*(value['cold_union_ratio']-1):+.2f}",
                        f"{value['rel_ppl_pct']:+.2f} " + interval(value["rel_ppl_pct_ci95"])])
        effects.append(row)
        p = record["plan"]
        controls.append([name, str(p["per_layer"]), f"{p['uniform_penalty']:.6f}",
                         f"{p['calibration_native']:,}", f"{p['calibration_target']:,}",
                         f"{p['calibration_matched']:,}", f"{record['tied_rows']:,}",
                         f"{record['checked_rows']:,}"])
    for mode, label in FAMILY_MODES.items():
        row = [label]
        for name in FAMILIES:
            m = models[name]["aggregates"][mode]
            if m["tokens"] != 3072:
                raise ValueError("incorrect family target count")
            row.extend([f"{m['cold_union']:,}", f"{m['ppl']:.3f}", f"{m['kl']:.3f}",
                        f"{100*m['top1_agreement']:.1f}"])
        methods.append(row)
    return [macro("FamilyRows", effects), macro("FamilyControlRows", controls), macro("FamilyFullRows", methods)]


def serving():
    report_data = report("verification_summary")
    rows = []
    for name in ("unpenalized", "uniform", "single", "prefix", "full"):
        r = report_data["arms"][name]
        rows.append([LABEL[name], f"{r['mean_server_tok_s']:.2f}", f"{r['client_e2e_tok_s']:.2f}",
                     f"{r['mean_ttft_ms']/1000:.2f}", f"{r['mean_tok_per_cycle']:.2f}",
                     f"{r['logical_decimal_mb_per_token']:.1f}"])
    return macro("ServingRows", rows)



SERVING_ARMS = (
    ("unpenalized", "Live", "Original"), ("uniform", "Live", "Uniform"),
    ("uniform_recover", "Live", "Uniform + reuse"), ("single", "Live", "Layered"),
    ("prefix", "Live", "Prefix"), ("mass", "Live", "Parallel"), ("paid", "Live", "Sequential"),
    ("fixed_uniform", "Blocks", "Uniform"), ("fixed_mass", "Blocks", "Parallel"),
    ("fixed_token_mass", "Tokens", "Parallel"), ("full", "Live", "Lookahead"),
)


def live_tables():
    repeated = report("routing_state_summary")
    arithmetic = report("numeric_summary")
    if repeated["measured_prompts_per_arm_total"] != 16 or arithmetic["n_items"] != 128:
        raise ValueError("mismatched live serving sample size")
    if set(repeated["arms"]) != {k for k, _, _ in SERVING_ARMS} or (
            set(arithmetic["arms"]) != set(repeated["arms"]) - {"full"}):
        raise ValueError("mismatched live policies")
    rows = []
    for key, cache, label in SERVING_ARMS:
        short = repeated["arms"][key]
        prompt = [f"{short['mean_server_tok_s']:.2f}", f"{short['client_e2e_tok_s']:.2f}",
                  f"{short['logical_decimal_mb_per_token']:.1f}", str(short["rounds_identical_text"])]
        if key == "full":
            answer = ["---"]*7
        else:
            data = arithmetic["arms"][key]
            answer = [str(data[k]) for k in ("correct", "truncated", "missing_answer")] + [
                f"{data['total_s']:,.0f}", f"{data['mean_server_tok_s']:.2f}",
                f"{data['aggregate_tok_per_s']:.2f}", f"{data['correct_per_minute']:.2f}"]
        rows.append([cache, label, *prompt, *answer])

    paired = []
    for key, r in arithmetic["paired_comparisons"].items():
        cand, control = key.split("_vs_")
        span = r["bootstrap_95_ci"]
        paired.append([LABEL[cand], LABEL[control], str(r["wins"]), str(r["losses"]),
                       f"{r['delta_pp']:+.2f}", interval(r["bonferroni_cp95_pp"]),
                       f"{r['mcnemar_two_sided_p']:.3f}" if r["mcnemar_two_sided_p"] >= .001 else "$<0.001$",
                       f"{r['wall_s_ratio']:.3f}", interval(span["wall_s_ratio_95_ci"], 3)])
    detail = []
    for key, _, _ in SERVING_ARMS:
        s = repeated["arms"][key]
        row = [LABEL[key], f"{s['mean_ttft_ms']/1000:.2f}", f"{s['mean_tok_per_cycle']:.2f}",
               f"{s['mean_accept_pct']:.1f}", f"{s['mean_hit_pct']:.1f}"]
        if key == "full":
            detail.append(row + ["---"]*5)
        else:
            a = arithmetic["arms"][key]
            detail.append(row + [f"{a['mean_ttft_s']:.2f}", f"{a['p95_ttft_s']:.2f}",
                                 f"{a['p95_request_s']:.2f}", f"{a['mean_completion_tokens']:.1f}",
                                 f"{a['logical_decimal_mb_per_output']:.1f}"])
    return [macro("LiveRows", rows), macro("ArithmeticPairRows", paired), macro("LiveDetailRows", detail)]



def balanced_tables():
    from scripts.summarize_counterbalanced import FROZEN
    return _paired_tables("counterbalanced", "Balanced", FROZEN, 288)


def budget_table():
    from scripts import summarize_budget as check
    data = report("budget_summary")
    if (data["plan_sha256"] != check.FROZEN or (data["original_cap"], data["repeat_cap"]) != (448, 896)
            or (data["original"]["n"], data["repeat"]["n"]) != (288, 288)):
        raise ValueError("different budget study")
    rows = []
    for arm in check.study.ARMS:
        a, b = (data[key]["arms"][arm] for key in ("original", "repeat"))
        transitions, prints = data["transitions"]["per_policy"][arm], data["fingerprints"][arm]
        if (prints["original_stops"] + a["truncated"] != 288 or sum(transitions.values()) != 288
                or sum(v for k, v in transitions.items() if k.endswith("_correct")) != b["correct"]):
            raise ValueError("inconsistent paired outcomes")
        rows.append([LABEL[arm], str(a["truncated"]), str(transitions.get("cut_to_correct", 0)),
                     str(prints["stopped_twice"]), str(prints["identical_digest"]),
                     str(b["correct"]), str(b["truncated"]), f'{b["total_s"]:,.0f}',
                     f'{b["mean_completion_tokens"]:.1f}', f'{b["correct_per_minute"]:.2f}'])
    return [macro("BudgetRows", rows)]


def code_tables():
    from scripts.summarize_code import FROZEN
    return _paired_tables("code", "Code", FROZEN, 164)


def code_checks():
    from scripts.summarize_code_checks import FROZEN, base
    data = report("code_checks_summary")
    if data.get("complete") is not True or data["plan_sha256"] != FROZEN:
        raise ValueError("incomplete or mismatched expanded grading study")
    rows = []
    for arm in base.ARMS:
        a, b = (data[scope]["arms"][arm] for scope in ("all_tasks", "excluding_repair"))
        if (a["tasks"], b["tasks"]) != (164, 163):
            raise ValueError("unexpected task counts in expanded checks")
        rows.append([LABEL[arm]] + list(map(str, (
            a["matched_responses"], a["prior_programs"], a["matched_programs"],
            a["regenerated_programs"], a["original"].get("pass", 0),
            a["rejected"], a["expanded_only"], a["joint"],
            b["original"].get("pass", 0), b["joint"]))))
    return [macro("ExpandedRows", rows)]


def substitute_tables():
    from scripts import summarize_substitutes as subs
    from scripts.summarize_substitutes import trial
    data = report("substitute_summary")
    if (data["plan_sha256"] != trial.FROZEN or data["primary"] != trial.PRIMARY
            or data.get("recorded_runtime_sha256") != subs.RECORDED_RUNTIME_SHA256
            or data.get("recorded_runtime_versions") != subs.RECORDED_RUNTIME_VERSIONS
            or data.get("comparison_scope") != "within-run-only"):
        raise ValueError("changed text experiment")
    labels = {"exact": "Original", "proposal": "Proposal", "restricted": "Restricted",
              "full": "All eligible", "exchange": "Exchange"}
    inputs, metrics, pairs = [], [], []
    for kind, name in (("math", "Math"), ("code", "Code")):
        group = data["corpora"][kind]
        if group["positions"] != 12288 or group["layer_rows"] != 491520:
            raise ValueError("wrong number of targets or layer positions")
        fixed = group["at_restricted_inputs"]
        for key in ("full", "exchange"):
            inputs.append([name, labels[key], *(f"{fixed[key+'_'+col]:,}" for col in (
                "changes", "strict_gains", "tv_increases")), f"{fixed[key+'_gain']:+.3f}",
                f"{fixed[key+'_tv_delta']:+.3f}"])
        for key in trial.MODES:
            m = group["metrics"][key]
            metrics.append([name, labels[key], f"{m['cold_union']:,}", f"{m['ppl']:.4f}",
                            f"{m['kl']:.4f}", f"{100*m['top1_agreement']:.2f}", f"{m['gate_tv']:.4f}"])
        for a, b in (("restricted", "proposal"), ("full", "restricted"), ("exchange", "restricted")):
            c = group["contrasts"][f"{a}_vs_{b}"]
            pairs.append([name, labels[a], labels[b], f"{100*(c['cold_union_ratio']-1):+.2f}",
                          f"{c['rel_ppl_pct']:+.2f}", interval(c["rel_ppl_pct_ci95"]),
                          f"{c['kl_diff']:+.4f}", interval(c["kl_diff_ci95"], 4)])
    return [macro("SubstituteInputs", inputs), macro("SubstituteRows", metrics), macro("SubstitutePairs", pairs)]


def prior_tables():
    from scripts.bench_prior_serving import ARMS, FROZEN
    return _paired_tables("prior", "Prior", FROZEN, 192, policies=ARMS, plan_name="prior_serving")


def _paired_tables(study, name_prefix, plan_sha, items, *, policies=None, plan_name=None):
    from scripts import summarize_counterbalanced as trial
    ARMS = policies or trial.ARMS
    _, BASE, REUSE = ARMS
    data = report(study+"_summary")
    ref = data["conditional_randomization"]
    if (data.get("complete") is not True or data.get("n_items") != items
            or data.get("plan_sha256") != plan_sha or set(data["arms"]) != set(ARMS)
            or ref.get("assignments") != 216):
        raise ValueError("incomplete balanced study")
    plan = json.loads((ROOT / "artifacts" / ((plan_name or study)+"_plan.json")).read_text())
    rows, slots, block_rows, pairs = [], [], [], []
    for arm in ARMS:
        a = data["arms"][arm]
        rows.append([LABEL[arm], str(a["correct"]), str(a["truncated"]), str(a["missing_answer"]),
                     f"{a['total_s']:,.0f}", f"{a['mean_completion_tokens']:.1f}",
                     f"{a['mean_ttft_s']:.2f}", f"{a['mean_server_tok_s']:.2f}",
                     f"{a['aggregate_tok_per_s']:.2f}", f"{a['logical_decimal_mb_per_output']:.1f}",
                     f"{a['correct_per_minute']:.2f}"])
        for i, slot in enumerate(a["by_slot"]):
            slots.append([LABEL[arm], str(i+1), str(slot["correct"]), str(slot["truncated"]),
                          f"{slot['total_s']:.1f}", f"{slot['mean_ttft_s']:.2f}",
                          f"{slot['p95_request_s']:.2f}", f"{slot['mean_server_tok_s']:.2f}",
                          f"{slot['aggregate_tok_per_s']:.2f}", f"{slot['correct_per_minute']:.2f}"])
    for i, b in enumerate(plan["blocks"]):
        row = [str(i+1), "".join("ABC"[ARMS.index(arm)] for arm in b["order"])]
        if study == "code":
            row.append(str(len(b["items"])))
        for arm in ARMS:
            m = data["arms"][arm]["by_block"][i]
            row += [str(m["correct"]), f"{m['total_s']:.1f}", f"{m['correct_per_minute']:.2f}"]
        block_rows.append(row)
    for name in (f"{REUSE}_vs_{BASE}", f"{BASE}_vs_{ARMS[0]}", f"{REUSE}_vs_{ARMS[0]}"):
        cand, base = name.split("_vs_")
        r = data["paired_comparisons"][name]
        ci = r["bootstrap_95_ci"]
        pairs.append([LABEL[cand], LABEL[base], str(r["wins"]), str(r["losses"]),
                      f"{r['delta_pp']:+.2f}", interval(ci["accuracy_diff_pp_95_ci"]),
                      f"{r['correct_per_minute_diff']:+.2f}", interval(ci["correct_per_minute_diff_95_ci"])])
    output = [macro(name_prefix+"Rows", rows), macro(name_prefix+"PairRows", pairs),
              macro(name_prefix+"SlotRows", slots), macro(name_prefix+"BlockRows", block_rows)]
    if study == "code":
        notes = []
        for arm in ARMS:
            counts = data["outcomes"][arm]
            if sum(counts.values()) != items or counts.get("pass", 0) != data["arms"][arm]["correct"]:
                raise ValueError("inconsistent outcome counts")
            fields = ("pass", "length", "empty", "syntax", "assertion", "exception",
                      "entry", "unsupported", "memory", "timeout", "killed")
            if set(counts).difference(fields):
                raise ValueError("unknown outcome")
            notes.append([LABEL[arm], *(str(counts.get(k, 0)) for k in fields)])
        output.append(macro("CodeOutcomeRows", notes))
    return output


def supplement():
    rows = [[f"{r['budget']:,}", f"{r['priced_size']:,}", f"{r['exact_objective']:.5f}",
             f"{r['relative_gap']*100:.3f}"] for r in report("allocation_audit")["budgets"]]
    audit = report("paper_audit")
    pool = audit["quality"]["DeepSeek-V4.1"]
    tasks = {k: v for pair in pool["full"] for k, v in pair["tasks"].items()}
    tasks["all"] = pool["full_pool"]
    history = []
    for key, label in (("humaneval", "HumanEval"), ("gsm8k", "GSM8K"), ("niah", "Retrieval"),
                       ("math500", "MATH"), ("mbpp_plus", "MBPP+"), ("all", "Pooled")):
        r = tasks[key]
        history.append([label] + [str(r[k]) for k in ("n", "baseline_passed", "candidate_passed", "wins", "losses")]
                       + [str(r["truncated"][k]) for k in ("baseline", "candidate")])
    ext = []
    for name, s in audit["perplexity"]["external"]["models"].items():
        r = s["calibrated_luckyroute"]
        ext.append([name, f"{s['exact']['ppl']:.3f}", f"{r['ppl']:.3f}",
                    f"{r['delta_ppl_pct']:+.2f}", f"{r['kl_exact_to_candidate_nats']:.3f}"])
    return [macro("AllocationRows", rows), macro("HistoricalRows", history), macro("ExternalRows", ext)]


def dispatch_table():
    data = report("dispatch_summary")
    if data["device"] != "Apple M2 Ultra" or data["calls_timed"] != 57600:
        raise ValueError("unexpected gate experiment")
    rows = []
    for r in data["summary"]:
        vals = r["us_per_call"]
        deltas = r["paired_difference_us"]
        cells = [str(r["width"]), {"queue": "Once", "each": "Each"}[r["sync"]]]
        for a, b in (("layered", "prefix"), ("uniform", "uniform_recover"), ("parallel", "sequential")):
            d = deltas[b+"_vs_"+a]["median"]
            cells += [f"{vals[a]['median']:.2f}", f"{vals[b]['median']:.2f}", f"{d:+.2f}"]
        rows.append(cells)
    return [macro("DispatchRows", rows)]


def suffix_table():
    data = report("suffix_summary")
    if data["forwards"] != 1344 or data["native_checks"] != 7680:
        raise ValueError("unexpected suffix comparison")
    names = {"native": "Original", "prefix": "Prefix", "whole": "Lookahead",
             "uniform": "Uniform + reuse", "whole_uniform": "Uniform + full",
             "parallel": "Parallel", "whole_parallel": "Parallel + full"}
    rows = []
    for kept, effects in data["effects"].items():
        for code, name in names.items():
            x = effects[code]
            fields = ("passages_with_route_change", "first_change_in_recovery", "changed_layer_positions",
                      "changed_logits", "changed_top1")
            change = x["boundary_nll_difference"]
            loss = "0.000" if change == 0 else (
                f"{change:+.5f}" if abs(change) < .0005 else f"{change:+.3f}")
            rows.append([kept, name, *(f"{x[k]:,}" for k in fields), f"{x['mean_kl']:.4f}",
                         f"{x['max_logit_difference']:.3f}", loss,
                         interval(x["boundary_nll_ci95"], 3)])
    return [macro("SuffixRows", rows)]


def verify_metal():
    """Bind synthetic kernel checks to the tested implementations."""
    from scripts.check_recovery_records import run_modes
    run_modes(["epoch", "prior"])
    module_hash = hashlib.sha256((ROOT / "luckyroute/mass_metal.py").read_bytes()).hexdigest()
    for mode in ("paid", "mass", "uniform"):
        result = report(mode + "_metal")
        if (result["module_sha256"] != module_hash or result["device"] != "Apple M2 Ultra"
                or result["cases"] != 753 or result["positions"] != 5105
                or result["seed"] != 910 or result["credit_paid"] is not (mode == "paid")
                or result["uniform_reuse"] is not (mode == "uniform")
                or result["weights_bitwise_equal_on_matched_ids"] is not True
                or result["ids_equal_numpy"] is not True):
            raise ValueError("inconsistent or stale kernel verification")


def rate_table():
    data = report("task_rates")
    rows = []
    tests = []
    for study, label in (("arithmetic", "GSM8K"), ("programming", "HumanEval"), ("prior", "Range")):
        a, b, c = (("reset", "prior", "carry") if study == "prior"
                   else ("unpenalized", "uniform", "uniform_recover"))
        for l, r, contrast in ((c, b, "C minus B"), (b, a, "B minus A"), (c, a, "C minus A")):
            record = data[study][f"{l}_vs_{r}"]
            q = record["components"]
            if len(record["leave_one_group_out"]) != 12:
                raise ValueError("incomplete leave-one-group-out comparison")
            rows.append([label, contrast, *(f"{q[k]:+.3f}" for k in
                         ("answers", "first_text", "length", "remaining", "total")),
                         interval([record["minimum"], record["maximum"]], 3)])
        swap = data["swap_diagnostic"][study]
        if (swap["threshold_mb"] != 1024 or swap["primary"] != f"{c}_vs_{b}"
                or swap["groups_left"] != 12-len(swap["omit_one_based"])):
            raise ValueError("swap comparison uses inconsistent thresholds or groups")
        filtered = swap["filtered_rate_change"]
        tests.append([label, *(f"{data['sensitivity'][study][k]:.4f}" for k in ("raw", "holm")),
                      f"{swap['max_delta_mb']:.0f}", str(swap["groups_left"]),
                      "--" if filtered is None else f"{filtered:+.3f}"])
    return [macro("RateRows", rows), macro("RateTests", tests)]


def verifier_calls():
    obs = report("verifier_calls")
    prompts = obs["prompts"]
    if obs["pilot"] or len(prompts) != 8 or obs["total"]["causal_changes"]:
        raise ValueError("expected complete verified calls")
    fields = ("cycles", "width", "unretained_inputs", "shortened_calls", "shortened_retained",
              "changed_calls", "changed_last", "changed_positions", "changed_layer_rows")
    rows = [[str(i), *(str(item[f]) for f in fields)] for i, item in enumerate(prompts.values(), 1)]
    if any(sum(item[f] for item in prompts.values()) != obs["total"][f] for f in fields):
        raise ValueError("inconsistent observation totals")
    rows.append([r"\midrule Total", *(str(obs["total"][f]) for f in fields)])
    return [macro("CallRows", rows)]


def partitions():
    obs = report("epochs_summary")
    if obs["pilot"]:
        raise ValueError("expected complete partition comparison")

    def row(entry, fields):
        totals = entry["totals"]
        if len(entry["prompts"]) != 8 or any(
                sum(p[k] for p in entry["prompts"].values()) != totals[k] for k in fields):
            raise ValueError("inconsistent partition totals")
        return [f"{totals[k]:,}" for k in fields]

    run_fields = ("calls", "verified", "kept", "rejections", "unretained",
                  "substitutions_call", "substitutions_epoch", "cold_per_call_local", "cold_per_call_epoch")
    pair_fields = ("same_stream", "common_inputs", "paired_layer_rows", "native_changes",
                   "proposal_changes", "decision_changes", "matched_epoch_histories",
                   "changed_with_matched_history")
    runs, comparisons = [], []
    for key, label in (("call", "Reset"), ("epoch", "Carry")):
        for suffix, schedule in (("", "Usual"), ("_short", "Short")):
            runs.append([label, schedule, *row(obs["modes"][key+suffix], run_fields)])
        comparisons.append([label, *row(obs["pairs"][key+"_vs_"+key+"_short"], pair_fields)])
    return [macro("PartitionRows", runs), macro("PartitionPairs", comparisons)]


def partition_tasks():
    obs = report("partition_summary")
    if not obs["complete"] or obs["carry_vs_reset"]["n"] != 40:
        raise ValueError("incomplete scored partition comparison")
    rows = []
    for key, label in (("call", "Reset"), ("epoch", "Carry")):
        for suffix, schedule in (("", "Usual"), ("_short", "Short")):
            values = obs["runs"][key+suffix]
            if (values["questions"] != 40 or (values["wide"] == 0) != bool(suffix)
                    or values["retained"] + values["dropped"] != values["verified"]):
                raise ValueError("inconsistent schedule or retention")
            count = obs["engine_counters"][key]["all"]["short" if suffix else "usual"]
            if (count["calls"] != values["calls"] or count["tokens"] != values["tokens"]
                    or count["hits"] + count["misses"] != count["lookups"]):
                raise ValueError("inconsistent cache counters")
            rows.append([label, schedule, *(f"{values[k]:,}" for k in
                        ("calls", "wide", "verified", "retained", "tokens", "correct", "truncated", "missing")),
                        f"{count['lookups']:,}", f"{count['misses']:,}"])
    return [macro("ScoredPartitionRows", rows)]


def sequential_curve():
    d = report("paid_curve")
    primary = report("paid_primary")
    if (d["full_primary"]["at_original"] != primary["widths"]["8"]["paid_union"]
            or d["pilot"]["parallel_target"] != d["pilot"]["exact_fit_cost"]
            or d["pilot_grid"] != 87 or d["grid_ceiling"] != .197):
        raise ValueError("sequential calibration does not match the paper controls")
    rows = []
    for key, name in (("pilot", "Calibration"), ("later", "Remaining"), ("separate", "Other prefixes")):
        s = d[key]
        rows.append([name]+[f"{s[k]:,}" for k in (
            "blocks", "blocks_with_increase", "history_intervals", "total_changes",
            "total_increases", "parallel_target", "grid_cost", "exact_fit_cost")])
    return macro("SequentialCurveRows", rows)


def score_edits():
    sens = report("score_sensitivity")
    rates = report("task_rates")
    contrasts = sens["contrasts"]
    rows = []
    for study, label, expected_pairs in (
        ("arithmetic", "GSM8K", 288),
        ("programming", "HumanEval", 164),
        ("prior", "Range", 192),
    ):
        a, b, c = (("reset", "prior", "carry") if study == "prior"
                   else ("unpenalized", "uniform", "uniform_recover"))
        for left, right, contrast in ((c, b, "C minus B"), (b, a, "B minus A"), (c, a, "C minus A")):
            key = f"{left}_vs_{right}"
            entry = contrasts[study][key]
            if entry["total_pairs"] != expected_pairs:
                raise ValueError(f"unexpected total_pairs for {study} {key}")
            rate_info = rates[study][key]
            obs_rate = rate_info["components"]["total"]
            if abs(entry["rate"]["observed"] - obs_rate) > 1e-12:
                raise ValueError(f"mismatched observed rate for {study} {key}")
            counts = entry["counts"]
            ctrl, cand = counts["control"], counts["candidate"]
            obs_count = int(entry["count"]["observed"])
            if cand["correct"] - ctrl["correct"] != obs_count:
                raise ValueError(f"mismatched observed count delta for {study} {key}")
            if ctrl["correct"] + ctrl["cuts"] > expected_pairs or cand["correct"] + cand["cuts"] > expected_pairs:
                raise ValueError(f"counts exceed total_pairs for {study} {key}")
            if entry["shared_passing_programs"] > min(ctrl["correct"], cand["correct"]):
                raise ValueError(f"shared_passing_programs exceeds observed passes for {study} {key}")
            edit_budgets = entry["rate"]["edit_budgets"]
            max_edits = int(edit_budgets[-1])
            rev_count = entry["count"]["minimum_edits_to_reverse"]
            rev_rate = entry["rate"]["minimum_edits_to_reverse"]
            rate_range = interval([entry["rate"]["minimum"], entry["rate"]["maximum"]], 3)
            rows.append([
                label,
                contrast,
                str(max_edits),
                f"{obs_count:+d}",
                "--" if rev_count is None else str(int(rev_count)),
                f"{entry['rate']['observed']:+.3f}",
                rate_range,
                "--" if rev_rate is None else str(int(rev_rate)),
            ])
    return macro("ScoreEdits", rows)


def render():
    verify_metal()
    tables = [placement(), *fixed_inputs(), *teacher_forcing(), *family_tables(), *recovery_controls(),
              *dispatch_table(), *suffix_table(), *verifier_calls(), *live_tables(), *balanced_tables(), *code_tables(),
              score_edits(), *substitute_tables(), *rate_table(), *prior_tables(), *partitions(), *partition_tasks(),
              serving(), sequential_curve(), *supplement()]
    return "% Generated by scripts/paper_evidence.py. Edit the input reports via their producers.\n" + "\n\n".join(tables) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--out", type=Path)
    args = p.parse_args()
    output = render()
    if args.check:
        if DEST.read_text() != output:
            raise SystemExit("Numerical tables are stale. Inspect source reports before regenerating.")
        print("Verified both papers' numerical tables")
    else:
        atomic_write_text(args.out or DEST, output)
