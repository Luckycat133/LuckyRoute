#!/usr/bin/env python3
"""Rebuild the follow-up's cache tables from checked CPU replay reports.

The table headers identify the destination. Any missing or duplicated
header is an error, as is changing the number or width of the rows.
The default is read-only. Use --write only after checking the reports.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text

MODES = {"call": "Reset, usual", "epoch": "Carry, usual",
         "call_short": "Reset, short", "epoch_short": "Carry, short"}
DRAFTS = ("epoch", "epoch_short")
RESERVES = (1, 4, 6, 42)


def cells(d, fields):
    return [d[k] for k in fields.split()]


def values(row):
    return [f"{x:,}" if type(x) is int else str(x) for x in row]


def epochs(e, effects):
    runs = e["modes"]
    result = {}
    for header, keys in (
        ("Server | Calls", "calls verified kept rejections unretained checked_layer_rows"),
        ("Input trace | First pass", "substitutions_first substitutions_call substitutions_epoch "
         "changed_before_boundary changed_after_boundary cold_per_call_local cold_per_call_epoch")):
        result[header] = [[name, *cells(runs[k]["totals"], keys)] for k, name in MODES.items()]
    result["Comparison | Equal"] = [
        [MODES[a]+" vs "+MODES[b], *cells(e["pairs"][a+"_vs_"+b]["totals"],
          "same_stream common_inputs paired_layer_rows native_changes proposal_changes decision_changes "
          "matched_epoch_histories changed_with_matched_history")]
        for a, b in (("call", "call_short"), DRAFTS, ("call", "epoch"), ("call_short", "epoch_short"))]
    rows = []
    for limit, variant in (("Seven", "usual"), ("One", "short")):
        d = effects["schedules"][variant]
        row = [limit, d["groups"]]
        for j in (0, 3):
            row.extend([d["observed"][j], f'{d["minimum"][j]:,}–{d["maximum"][j]:,}'])
        rows.append(row)
    result["Draft limit | Calls"] = rows
    return result


def budgets(d):
    ordinary = []
    debt = []
    for slots in (7040, 3600):
        for name in MODES:
            item = d[name]
            totals = (item if slots == 7040 else item["smaller"])["totals"]
            for alg in ("lru", "lfu"):
                ordinary.append([slots, MODES[name], alg.upper(), *[
                    totals[alg+"_"+key] for key in ("first", "call", "epoch", "protected", "coupled", "more_on_call")]])
            if name == "epoch":
                debt.append([slots, 0, totals["lru_protected"], "—", 0, 0, 0, 0])
                for k in ("1", "4", "16", "free"):
                    prefix = "lru_"+k+"_"
                    debt.append([slots, "None" if k == "free" else k,
                                 *(totals[prefix+v] for v in ("total", "topup", "more")),
                                 *(totals["peak_"+prefix+v] for v in ("call", "interval", "debt"))])
    return {"Slots | Input trace": ordinary, "Slots | Limit": debt}


def restoration(base, ordered, marked):
    results, reserve, strict = [], [], []
    for name in ("call", "call_short", "epoch", "epoch_short"):
        score = base[name]["summary"]["counts"]
        for n in (0, *RESERVES):
            old = score["reserved_"+str(n)]
            current = ordered[name]["counts"][str(n)]
            expected = Fraction(marked[name]["counts"][str(n)]["total"]) if n else Fraction(old["total"])
            if (current["repairs"] != old["repairs"] or current["offline"] > min(current["total"], expected, old["total"])
                    or n and marked[name]["counts"][str(n)]["repairs"] != current["repairs"]):
                raise ValueError("inconsistent repair totals or bound")
            row = [n, old["repairs"], old["total"], current["total"], f"{float(expected):,.2f}", current["offline"]]
            if name == "epoch":
                if expected.denominator == 1:
                    row[4] = int(expected)
                strict.append(row)
            if n:
                rule, mode = MODES[name].split(", ")
                results.append([rule, mode.title(), n, old["repairs"], old["total"],
                                current["total"], f"{float(expected):,.2f}", current["offline"]])
    for n, limit in [(s, 0) for s in (0, *RESERVES)]+[(0, s) for s in RESERVES]:
        name = f"reserved_{n}" if not limit else f"deferred_{limit}"
        row = base["epoch"]["summary"]["counts"][name]
        reserve.append([n, limit, *cells(row, "predicted_cold missing_hot demand repairs total peak_call_repairs")])
    return {"Reserved $s$ | Tolerance": reserve, "Spare slots per layer | Repairs": strict}, results


def rolling(runs):
    rows = []
    for mode, label in zip(DRAFTS, ("Usual", "Short")):
        for name, rule in (("group", "Group of eight"), ("rolling", "Last seven"), ("capacity", "By capacity")):
            d = runs[mode]["summary"][name]
            rows.append([label, rule, *cells(d, "retained_substitutes cold_per_call peak_pins lru lfu "
                                            "lru_coupled lfu_coupled offline")])
    return {"Schedule | Rule | Omitted": rows}


def pinning(d, prior):
    limits, fitted = [], []
    cap_rows, allocation = [], []
    for n in (0, 6, 12, 24, 48, "capacity"):
        r = d["schedules"]["epoch"]["summary"][str(n)]
        col = -1 if n == "capacity" else n
        if r["omitted"] != d["curves"]["online"]["loss"][col]:
            raise ValueError("inconsistent omission and capacity tables")
        limits.append(["$C-48$" if n == "capacity" else n, r["omitted"], d["curves"]["opt"]["loss"][col],
                       *cells(r, "cold_per_call lru lru_coupled lfu_coupled offline")])
    for name, group in (("online", "Recency"), ("opt", "Offline")):
        cap_rows.append([group, *[d["curves"][name]["loss"][n] for n in (0, 6, 12, 24, 32, 48, -1)]])
    for key, title, label in (("generation", "Eight verifier prompts", "Verifier"),
                              ("passages", "Sixteen text passages", "Passages")):
        row = [title]
        for policy, method in (("recency", "Recency"), ("weighted_32", "Weighted")):
            r = prior[key]["policies"][policy]["allocation"]
            row.extend(cells(r["12"], "flat cross_fit"))
            allocation.append([label if policy == "recency" else "", method,
                               *(v for n in ("6", "12", "24") for v in cells(r[n], "flat cross_fit"))])
        fitted.append(row)
    return {"Pin limit | Omitted": limits, "Fixed list inputs | Recency": fitted}, cap_rows, allocation



def physical(live, guard, forecast, intervals, *, pilot=False):
    count = 2 if pilot else 96
    if (any(x["pilot"] is not pilot or x["frozen"] != live["frozen"]
            for x in (live, guard, forecast, intervals))
            or not live["complete"] or live["arms"] != (3 if pilot else 36)
            or any(q["questions"] != count for q in (guard, forecast, intervals))
            or set(guard["per_request"]) != set(intervals["per_request"])
            or set(forecast["per_request"]) != set(intervals["per_request"])
            or forecast["training"] != intervals["training"]
            or forecast["minimum"] != intervals["totals"]["minimum"]):
        raise ValueError("replacement summaries cover different experiments")
    ref = live["live"]["plain"]["misses"]
    if (guard["totals"]["0"]["misses"] != ref or forecast["totals"]["reference"]["misses"] != ref
            or intervals["totals"]["reference"] != ref or live["simulated"]["minimum"]["plain"]["0"] != forecast["minimum"]):
        raise ValueError("inconsistent replacement totals")
    keys = {"1": "one", "4": "four", "16": "forecast", "64": "sixty_four"}
    for i, e in intervals["per_request"].items():
        old = forecast["per_request"][i]
        if (e["reference"] != old["reference"]["misses"] or e["minimum"] != old["minimum"]
                or e["high"] != intervals["high"] or e["reference"] != guard["per_request"][i]["0"]["misses"]):
            raise ValueError(f"inconsistent reference or calibration for {i}")
        for limit, key in keys.items():
            row = e["by_limit"][limit]["fixed"]
            if (row["saved"] != e["reference"] - old[key]["misses"]
                    or row["peak"] != old[key]["peak_combined"]
                    or cells(row, "worst_interval new_holes") != cells(old[key], "worst_interval new_holes")):
                raise ValueError(f"fixed-price decisions differ for {i}")
    actual, caps, predictions, bounds = [], [], [], []
    for key, label in (("plain", "Ordinary"), ("guard", "Protected"), ("short", "Protected, short")):
        q = live["live"][key]
        if q["questions"] != count or q["lookups"] > q["engine_lookups"] or q["misses"] > q["engine_misses"]:
            raise ValueError("inconsistent verifier and engine scopes")
        actual.append([label, *cells(q, "calls verified dropped lookups misses pin_lookups pin_misses engine_misses")])
    for limit in ("0", "1", "4", "16", "64", "256", "unlimited"):
        q = guard["totals"][limit]
        caps.append(["None" if limit == "unlimited" else limit,
                     *cells(q, "misses change pin_misses pin_victims fewer more peak_combined worst_interval")])
    for key, label in (("reference", "Loader"), ("roster", "Logical roster"), ("training", "Training counts"),
                       ("recency", "Recency"), ("frequency", "Frequency"), ("no_premium", "Forecast, no premium"),
                       ("forecast", "Forecast"), ("unlimited", "Forecast, uncapped"),
                       ("unlimited_free", "Forecast, uncapped and free"),
                       ("lru", "Independent LRU"), ("decay", "Independent LFU"),
                       ("standalone", "Independent forecast")):
        q = forecast["totals"][key]
        predictions.append([label, *cells(q, "misses change fewer more worst_interval")])
    for k in keys:
        q = intervals["totals"]["by_limit"][k]
        bounds.append([k, q["packing"], q["ceiling"], *(q[m]["saved"] for m in
                       ("fixed", "repeat", "switch", "hindsight"))])
    return {"Live policy | Calls": actual, "Shared limit | Misses": caps,
            "Eviction priority | Misses": predictions, "Limit | Packing": bounds}, bounds



def forecast_tables(observed, duration, *, pilot=False):
    n = 2 if pilot else 72
    if (not observed["complete"] or observed["pilot"] != pilot or observed["arms"] != (3 if pilot else 36)
            or observed["frozen"] != duration["test"] or duration["questions"] != n or duration["limit"] != 16):
        raise ValueError("different replacement protocols")
    ref = observed["live"]["plain"]
    if ref["misses"] != duration["reference"]:
        raise ValueError("loader and duration counts disagree")
    totals, contrasts, outcomes = [], [], []
    for key, label in (("plain", "Ordinary"), ("roster", "Roster"), ("forecast", "Forecast")):
        row = observed["live"][key]
        if row["questions"] != n or row["misses"] > row["engine_misses"] or row["lookups"] < row["misses"]:
            raise ValueError("invalid worker totals")
        totals.append([label, *cells(row, "correct calls lookups misses"), row["engine_misses"]-row["misses"],
                       row["engine_misses"]])
        if key == "plain":
            continue
        d = observed["paired"][key+"_vs_plain"]
        shifts = cells(observed["replay"][key]["components"], "ranking start demand")
        if (sum(shifts) != d["verifier"] or d["verifier"] != row["misses"]-ref["misses"]
                or d["whole"] != d["verifier"]+d["other"] or d["whole"] != row["engine_misses"]-ref["engine_misses"]
                or d["fewer"]+d["tied"]+d["more"] != n):
            raise ValueError("unreconciled replacement difference")
        contrasts.append([label, *shifts, *cells(d, "verifier other whole fewer more")])
    for key in ("original", "pooled", "status", "competing", "duration", "free"):
        item = duration["totals"][key]
        if (item["saved"] != ref["misses"] - item["misses"] or item["saved"] != item["favorable"]-item["unfavorable"]
                or not 0 <= item["worst_interval"] <= item["peak"] <= 16
                or item["unfavorable"] > item["opened"] or item["opened"] > item["area"]):
            raise ValueError("inconsistent displacement or load accounting")
        outcomes.append([key.capitalize(), *cells(item, "misses saved favorable unfavorable opened area worst_interval")])
    if outcomes[4][1]-outcomes[2][1] != duration["contrast"]["change"]:
        raise ValueError("wrong duration comparison")
    return {"Live replacement | Correct": totals, "Change from Ordinary | Ranking": contrasts,
            "Simulated price | Misses": outcomes}, totals, outcomes



def attainable(report):
    rows = []
    for sample, name, n in (("protection", "Protection", 96), ("forecast", "Forecast", 72)):
        study = report[sample]
        if study["questions"] != n or len(study["per_request"]) != n:
            raise ValueError("wrong displacement traces")
        for k in ("1", "4", "16", "64"):
            q = study["by_limit"][k]
            if (not 0 <= q["forward"] <= q["greedy"] <= q["saved"] <= q["ceiling"] <= q["packing"]
                    or q["gap"] != q["ceiling"]-q["saved"] or not 0 <= q["loose"] <= q["certified"] <= n
                    or (k == "1" and q["saved"] != study["totals"]["optimal_saves"])):
                raise ValueError("inconsistent displacement bounds")
            rows.append([name, k, *cells(q, "ceiling forward greedy saved gap loose certified")])
    return rows


def quota_table(d, duration):
    if (d["questions"] != 72 or d["limit"] != 16 or d["candidate"] != "extra"
            or d["reference"] != duration["reference"] or d["test"] != duration["test"]
            or d["training"] != duration["training"] or d["totals"]["shared"] != duration["totals"]["original"]):
        raise ValueError("wrong local limit comparison")
    rows = []
    for name in ("shared", "tail", "split", "pool", "wide", "extra"):
        x = d["totals"][name]
        delta = x["misses"]-d["totals"]["shared"]["misses"]
        if (x["saved"] != x["favorable"]-x["unfavorable"] or x["misses"]+x["saved"] != d["reference"]
                or not 0 <= x["worst_interval"] <= x["peak"] <= d["limit"]):
            raise ValueError("inconsistent displacement counts")
        if name == "shared":
            fewer = more = 0
        else:
            c = d["contrasts"][name]
            if (c["change"] != delta or len(c["groups"]) != 12 or sum(c["groups"]) != delta
                    or c["fewer"]+c["more"]+c["tied"] != d["questions"]):
                raise ValueError("inconsistent quota comparison")
            fewer, more = cells(c, "fewer more")
        rows.append([name.capitalize(), *cells(x, "saved favorable unfavorable opened area worst_interval"),
                     delta, fewer, more])
    return rows


def rent_table(d, reference):
    if (d["pilot"] is not False or d["questions"] != 21 or d["limit"] != 16
            or d["primary"] != "full_minus_fixed" or d["reference"] != reference["reference"]
            or d["calls"] != reference["calls"] or d["flags"] != reference["flags"]
            or d["frozen"] != reference["frozen"] or set(d["per_request"]) != set(reference["per_request"])):
        raise ValueError("inconsistent displacement price summary")
    policies = (
        ("fixed", "Fixed"),
        ("discount", "Discount"),
        ("occupancy_only", "Occupancy"),
        ("full", "Lifetime"),
        ("wide", "Wide"),
    )
    ref_fixed = d["totals"]["fixed"]["misses"]
    rows = []
    for key, label in policies:
        tot = d["totals"][key]
        if (tot["misses"] + tot["saved"] != d["reference"]
                or tot["saved"] != tot["favorable"] - tot["unfavorable"]
                or tot["opened"] != tot["released"] + tot["unfavorable"] + tot["remaining"]
                or not 0 <= tot["worst_interval"] <= tot["peak"] <= d["limit"]):
            raise ValueError(f"inconsistent displacement totals for {key}")
        if key == "fixed":
            change = fewer = more = 0
            tied = d["questions"]
        else:
            c = d["contrasts"][key]
            change = tot["misses"] - ref_fixed
            if (c["change"] != change or len(c["groups"]) != 3 or sum(c["groups"]) != change
                    or c["fewer"] + c["more"] + c["tied"] != d["questions"]):
                raise ValueError(f"inconsistent displacement contrast for {key}")
            fewer, more, tied = c["fewer"], c["more"], c["tied"]
        rows.append([label, tot["misses"], change, fewer, more, tied,
                     tot["favorable"], tot["unfavorable"], tot["area"], tot["worst_interval"]])
    for req_id, req in d["per_request"].items():
        ref_req = reference["per_request"][req_id]
        if (req["calls"] != ref_req["calls"] or req["flags"] != ref_req["flags"]
                or req["reference"] != ref_req["reference"]
                or set(req["policies"]) != {"fixed", "discount", "occupancy_only", "full", "wide"}):
            raise ValueError(f"mismatched per-request metadata for {req_id}")
        for overlap in ("fixed", "discount"):
            if req["policies"][overlap] != ref_req["policies"][overlap]:
                raise ValueError(f"overlapping policy mismatch for {req_id}:{overlap}")
    return rows


def rolling_quality(report):
    if report["positions"] != 8192 or report["native_checks"] != 640:
        raise ValueError("incomplete rolling comparison")
    rows = []
    for prefix, policy in (("", "Original"), ("uniform_", "Uniform"), ("tv_", "TV")):
        for rule, label in ((("first", "First pass"), ("group", "Fixed groups"),
                             ("seven", "Last seven"), ("capacity", "By capacity"),
                             ("all", "All preceding")) if prefix else (("exact", "None"),)):
            key = prefix+rule
            m, counts = report["metrics"][key], report["replacement"][key]
            if m["cold_union"] != counts["initial"]:
                raise ValueError("different recorded demand")
            rows.append([policy, label, f"{m['ppl']:.4f}", f"{m['kl']:.4f}", f"{m['gate_tv']:.4f}",
                         m["cold_union"], *cells(counts, "lru lfu offline")])
    return {"Text policy | History": rows}


def timed_evictions(report, checked):
    if (report["n_items"] != 216 or checked["pilot"]
            or report["conditional_randomization"]["assignments"] != 216
            or any(r["requests"] != 72 for r in checked["arms"].values())):
        raise ValueError("incomplete replacement test")
    rates, misses = [], []
    for arm, label in (("plain", "Ordinary"), ("roster", "Roster"), ("forecast", "Forecast")):
        m, counts = report["arms"][arm], report["miss_diagnostics"][arm]
        rates.append([label, *cells(m, "correct truncated"), f"{m['total_s']:,.1f}",
                      f"{m['mean_ttft_s']:.2f}", f"{m['p95_request_s']:.2f}",
                      f"{m['mean_server_tok_s']:.2f}", f"{m['aggregate_tok_per_s']:.2f}",
                      f"{m['correct_per_minute']:.3f}"])
        misses.append([label, report["geometry"][arm]["calls"],
                       *cells(counts, "verifier_lookups victims verifier_misses outside_verifier_misses engine_misses")])
    return {"Timed policy | Correct": rates, "Timed policy | Calls": misses}


def substitutes(report):
    rows = []
    for key, label in (("math", "Math"), ("code", "Code")):
        d = report["corpora"][key]
        if d["positions"] != 12288 or d["native_checks"] != 960:
            raise ValueError("incomplete text transfer")
        for name, policy in (("exact", "Original"), ("proposal", "Proposal"), ("restricted", "Restricted"),
                             ("full", "All eligible"), ("exchange", "Exchange")):
            m = d["metrics"][name]
            rows.append([label, policy, f"{m['ppl']:.4f}", f"{m['kl']:.4f}", f"{m['gate_tv']:.4f}",
                         f"{100*m['top1_agreement']:.2f}", m["cold_union"]])
    return {"Text corpus | Selection": rows}


def rank_positions(report, positions):
    if positions["plan_sha256"] != report["plan_sha256"]:
        raise ValueError("different position study")
    segments = positions["segments"]
    rows = []
    fields = ("request_ms", "ttft_hundredths_ms", "verifier_misses", "moe_misses")
    for segment, label, n in (("early", "1–2", 24), ("later", "3–18", 192), ("full", "All", 216)):
        data = segments[segment]
        if data["n"] != n:
            raise ValueError("wrong number of requests")
        m = data["metrics"]
        for field in fields:
            d = m[field]
            if (d["delta"] != d["arms"]["forecast"]-d["arms"]["plain"]
                    or abs(d["mean"]*n-d["delta"]) > 1e-6
                    or d["leave_one_group_out"]["min"] > d["leave_one_group_out"]["max"]):
                raise ValueError("inconsistent position totals")
        time, first, verifier, whole = (m[k] for k in fields)
        rows.append([label, n, time["delta"], f'{time["mean"]:.1f}', f'{first["mean"]/100:.1f}',
                     verifier["delta"], whole["delta"], *cells(time["leave_one_group_out"], "min max")])
    for arm, rates in report["arms"].items():
        counts = report["miss_diagnostics"][arm]
        expected = (round(1000*rates["total_s"]), round(100*report["ttft"][arm]["sum_ms"]),
                    counts["verifier_misses"], counts["engine_misses"])
        for field, total in zip(fields, expected):
            sums = [segments[k]["metrics"][field]["arms"][arm] for k in ("early", "later", "full")]
            if sums[0]+sums[1] != sums[2] or sums[2] != total:
                raise ValueError("position sums disagree with the full study")
    return {"Position | Count": rows}


def priority_results(report):
    if report.get("pilot") or report.get("questions") != 21 or report.get("limit") != 16:
        raise ValueError("incomplete priority study")
    totals = report["totals"]
    rules = (("fixed", "Fixed"), ("discount", "Discount"), ("reverse", "Reverse"),
             ("head", "Head"), ("free", "Free"))
    if set(totals.keys()) != {k for k, _ in rules}:
        raise ValueError("unexpected priority rules")
    reference = report["reference"]
    rows = []
    for key, label in rules:
        t = totals[key]
        if (t["misses"] + t["saved"] != reference
                or t["saved"] != t["favorable"] - t["unfavorable"]
                or t["opened"] != t["unfavorable"] + t["released"] + t["remaining"]
                or t["within_two"] > t["released"]
                or t["peak"] > 16):
            raise ValueError(f"inconsistent priority totals for {key}")
        rows.append([label, t["saved"], t["favorable"], t["unfavorable"], t["opened"],
                     t["released"], t["within_two"], t["remaining"], t["area"], t["worst_interval"]])
    return {"Priority rule | Saved": rows}


def eviction_controls(data):
    cohorts = (("forecast_serving", 72), ("victim_order", 21))
    for name, n in cohorts:
        c = data["cohorts"][name]
        if c["questions"] != n or len(c["per_request"]) != n or c["limit"] != 16:
            raise ValueError(f"wrong cohort size or limit for {name}")
    ref72 = data["cohorts"]["forecast_serving"]["reference"]
    ref21 = data["cohorts"]["victim_order"]["reference"]
    controls = (
        ("shared", "Shared"),
        ("transition_shared", "Pair"),
        ("shuffled_shared", "Shuffled pair"),
        ("prior_shared", "Prior"),
        ("shuffled_prior_shared", "Shuffled prior"),
        ("wide", "Wide"),
        ("transition_wide", "Pair on Wide"),
        ("shuffled_wide", "Shuffled on Wide"),
        ("realized", "Realized"),
        ("cautious", "Cautious"),
    )
    rows = []
    for name, n in cohorts:
        c = data["cohorts"][name]
        if sum(r["reference"] for r in c["per_request"].values()) != c["reference"]:
            raise ValueError(f"inconsistent reference sum in {name}")
    for key, label in controls:
        t72 = data["cohorts"]["forecast_serving"]["totals"][key]
        t21 = data["cohorts"]["victim_order"]["totals"][key]
        for t, ref, name in ((t72, ref72, "forecast_serving"), (t21, ref21, "victim_order")):
            c = data["cohorts"][name]
            per_req = c["per_request"]
            if any(not isinstance(r["reference"], int) or r["reference"] <= 0 for r in per_req.values()):
                raise ValueError(f"inconsistent reference in {name}")
            sum_saved = sum(r[key]["saved"] for r in per_req.values())
            sum_adverse = sum(r[key]["adverse"] for r in per_req.values())
            max_worst = max(r[key]["worst"] for r in per_req.values())
            if (t["saved"] != t["favorable"] - t["adverse"]
                    or t["misses"] != ref - t["saved"]
                    or t["worst"] > c["limit"]
                    or sum_saved != t["saved"]
                    or sum_adverse != t["adverse"]
                    or max_worst != t["worst"]):
                raise ValueError(f"inconsistent eviction control {key} in {name}")
        rows.append([label, t72["saved"], t72["adverse"], t72["worst"],
                     t21["saved"], t21["adverse"], t21["worst"]])
    return {"Eviction control | Saved on 72": rows}


def staging_development(data):
    routers = (("exact", "Original"), ("mass_guard", "Mixture ceiling"))
    rows = []
    for mode, label in routers:
        mode_rows = data["policies"][mode]
        if len(mode_rows) != 36:
            raise ValueError(f"expected 36 rows for {mode}")
        for slots in (1, 3):
            by_ranker = {}
            for ranker in ("selective", "additive"):
                matches = [
                    r for r in mode_rows
                    if r["cutoff_rule"] == "a_audit"
                    and r["ranker"] == ranker
                    and r["slots"] == slots
                    and r["rate_pct"] == 5
                ]
                if len(matches) != 1:
                    raise ValueError(f"expected unique row for {mode} {ranker} slots={slots}")
                row = matches[0]
                per_span = row["per_span"]
                if len(per_span) != 12:
                    raise ValueError(f"expected 12 spans for {mode} {ranker} slots={slots}")
                totals = row["totals"]
                if (sum(s["covered"] for s in per_span) != totals["covered"]
                        or sum(s["wasted"] for s in per_span) != totals["wasted"]):
                    raise ValueError(f"totals mismatch vs per_span for {mode} {ranker} slots={slots}")
                if totals["covered"] < 0 or totals["wasted"] < 0:
                    raise ValueError(f"negative totals for {mode} {ranker} slots={slots}")
                by_ranker[ranker] = totals
            sel = by_ranker["selective"]
            add = by_ranker["additive"]
            rows.append([label, slots, sel["covered"], sel["wasted"], add["covered"], add["wasted"]])
    return {"Forecast score | Slots": rows}


def staging_economics(audit, layers):
    checks = audit["checks"]
    for name in (
        "domination_violations",
        "dp_ceiling_violations",
        "exact_static_mismatches",
        "feedback_violations",
        "nested_violations",
        "slot_one_skip_eq_uncut_violations",
    ):
        if checks[name] != 0:
            raise ValueError(f"audit check failed: {name}={checks[name]}")

    routers = (("exact", "Original"), ("mass_guard", "Mixture ceiling"))
    budget_rows = []
    projection_rows = []
    by_mode = audit["by_mode"]
    policies = layers["policies"]

    for mode, label in routers:
        mode_entries = by_mode[mode]
        policy = policies[mode]
        policy_cutoff = policy["cutoff"]
        policy_fit = policy["fit_sha256"]

        slot_rows = {}
        for slots in (1, 3):
            matches = [
                r for r in mode_entries
                if r["ranker"] == "additive"
                and r["slots"] == slots
                and r["rate_pct"] == 5
                and r["cutoff_rule"] == "a_audit"
            ]
            if len(matches) != 1:
                raise ValueError(f"expected unique additive row for {mode} slots={slots}")
            entry = matches[0]
            if entry["fit_sha256"] != policy_fit:
                raise ValueError(f"fit_sha256 mismatch for {mode} slots={slots}")
            if slots == 3 and entry["cutoff"] != policy_cutoff:
                raise ValueError(f"cutoff mismatch for {mode} slots=3")

            per_span = entry["per_span"]
            if len(per_span) != 12:
                raise ValueError(f"expected 12 per_span entries for {mode} slots={slots}")

            totals = entry["totals"]
            fb = entry["feedback"]
            selected_target = fb["selected_target"]
            if selected_target < 0:
                raise ValueError(f"negative selected_target for {mode} slots={slots}")
            for s in per_span:
                if s["feedback_target"] != selected_target:
                    raise ValueError(f"feedback_target mismatch for {mode} slots={slots}")

            req_keys = (
                "static_covered",
                "static_wasted",
                "feedback_covered",
                "feedback_wasted",
                "cut_covered",
                "uncut_covered",
                "skip_covered",
            )
            for k in req_keys:
                if totals[k] < 0:
                    raise ValueError(f"negative total {k} for {mode} slots={slots}")
                if sum(s[k] for s in per_span) != totals[k]:
                    raise ValueError(f"sum mismatch for {k} in {mode} slots={slots}")
            for s in per_span:
                for k in req_keys:
                    if s[k] < 0:
                        raise ValueError(f"negative span {k} for {mode} slots={slots}")

            slot_rows[slots] = totals
            budget_rows.append([
                label,
                slots,
                selected_target,
                totals["static_covered"],
                totals["static_wasted"],
                totals["feedback_covered"],
                totals["feedback_wasted"],
                totals["cut_covered"],
                totals["uncut_covered"],
                totals["skip_covered"],
            ])

        totals_s3 = slot_rows[3]
        records = policy["records"]
        cert_layers = policy["certificate_95"]
        k_val = len(cert_layers)
        if not (0 <= k_val <= 39):
            raise ValueError(f"invalid K={k_val} for {mode}")

        rule_names = (
            "certified_95",
            f"first_k{k_val}",
            f"last_k{k_val}",
            f"evenly_spaced_k{k_val}",
        )
        by_rule = {}
        for rule in rule_names:
            rmatches = [r for r in records if r["rule"] == rule]
            if len(rmatches) != 1:
                raise ValueError(f"expected unique record for {mode} rule={rule}")
            rec = rmatches[0]
            if len(rec["active_layers"]) != k_val:
                raise ValueError(f"active_layers length mismatch for {mode} rule={rule}")
            spans = rec["per_span"]
            if len(spans) != 12:
                raise ValueError(f"expected 12 spans for {mode} rule={rule}")
            rt = rec["totals"]
            for field in ("projections", "full_projections", "hits", "retained_floor", "waste", "full_hits", "full_waste"):
                if rt[field] < 0:
                    raise ValueError(f"negative {field} for {mode} rule={rule}")
                if sum(s[field] for s in spans) != rt[field]:
                    raise ValueError(f"span sum mismatch for {field} in {mode} rule={rule}")
            for s in spans:
                if not (s["retained_floor"] <= s["hits"]):
                    raise ValueError(f"retained_floor > hits in span for {mode} rule={rule}")
                if not (s["waste"] <= s["full_waste"]):
                    raise ValueError(f"waste > full_waste in span for {mode} rule={rule}")
            active_layers = rec["active_layers"]
            if len(set(active_layers)) != len(active_layers) or any(not (1 <= lid <= 39) for lid in active_layers):
                raise ValueError(f"invalid active_layers IDs for {mode} rule={rule}")
            if rule == "certified_95" and list(active_layers) != list(cert_layers):
                raise ValueError(f"certified_95 active_layers mismatch for {mode}")
            for s in spans:
                if s["projections"] != 64 * k_val:
                    raise ValueError(f"invalid span projections for {mode} rule={rule}")
                if s["full_projections"] != 64 * 39:
                    raise ValueError(f"invalid span full_projections for {mode} rule={rule}")
            if rt["projections"] != 12 * 64 * k_val:
                raise ValueError(f"invalid projections for {mode} rule={rule}")
            if rt["full_projections"] != 12 * 64 * 39:
                raise ValueError(f"invalid full_projections for {mode} rule={rule}")
            if rt["full_hits"] != totals_s3["static_covered"] or rt["full_waste"] != totals_s3["static_wasted"]:
                raise ValueError(f"full_hits/full_waste mismatch vs slots=3 static for {mode} rule={rule}")
            by_rule[rule] = rt

        cert = by_rule["certified_95"]
        first = by_rule[f"first_k{k_val}"]
        last = by_rule[f"last_k{k_val}"]
        spaced = by_rule[f"evenly_spaced_k{k_val}"]
        projection_rows.append([
            label,
            k_val,
            cert["projections"],
            cert["full_hits"],
            cert["retained_floor"],
            cert["hits"],
            cert["waste"],
            first["hits"],
            last["hits"],
            spaced["hits"],
        ])

    return {
        "Budget audit | Slots": budget_rows,
        "Projection policy | Layers": projection_rows,
    }


def staging_transfer(summary, transfer):
    order = (
        ("math:exact", "Math, Original"),
        ("math:mass_guard", "Math, Mixture ceiling"),
        ("code:exact", "Code, Original"),
        ("code:mass_guard", "Code, Mixture ceiling"),
    )
    policies = summary["policies"]
    contrasts = summary["contrasts"]
    by_task = transfer["by_task"]
    sparse_by_task = transfer["sparse_by_task"]
    r1, r2 = [], []
    for key, label in order:
        if len(policies[key]) != 36:
            raise ValueError(f"Expected 36 policy rows for {key}, got {len(policies[key])}")
        p_rows = [r for r in policies[key] if r.get("slots") == 3 and r.get("cutoff_rule") == "a_audit"]
        if len(p_rows) != 3:
            raise ValueError(f"Expected 3 filtered policy rows for {key}, got {len(p_rows)}")
        sel = [r for r in p_rows if r.get("ranker") == "selective"]
        add = [r for r in p_rows if r.get("ranker") == "additive"]
        if len(sel) != 1 or len(add) != 1 or len(sel[0].get("per_span", [])) != 12 or len(add[0].get("per_span", [])) != 12:
            raise ValueError(f"Expected 1 selective and 1 additive row with 12 spans each for {key}")
        s_tot = sel[0]["totals"]
        a_tot = add[0]["totals"]
        if s_tot["demand"] != a_tot["demand"]:
            raise ValueError(f"Demand mismatch for {key}")
        prim = [c for c in contrasts[key]["primary_slots3"] if c.get("primary") is True and c.get("cutoff_rule") == "a_audit"]
        if len(prim) != 1:
            raise ValueError(f"Expected single primary contrast for {key}")
        c = prim[0]
        if int(c["sum_delta_covered"]) != int(a_tot["covered"] - s_tot["covered"]):
            raise ValueError(f"Delta covered mismatch for {key}")
        if int(c["sum_delta_wasted"]) != int(a_tot["wasted"] - s_tot["wasted"]):
            raise ValueError(f"Delta wasted mismatch for {key}")
        t_rows = [r for r in by_task[key] if r.get("ranker") == "additive" and r.get("slots") == 3]
        if len(t_rows) != 1:
            raise ValueError(f"Expected 1 transfer row for {key}")
        t = t_rows[0]["totals"]
        if not (t["static_mismatch"] == 0 and (t["demand"], t["static_covered"], t["static_wasted"]) == (a_tot["demand"], a_tot["covered"], a_tot["wasted"])):
            raise ValueError(f"Transfer static totals mismatch for {key}")
        sp_rows = [r for r in sparse_by_task[key]["records"] if r.get("rule") == "certified_95"]
        if len(sp_rows) != 1:
            raise ValueError(f"Expected 1 certified_95 sparse record for {key}")
        sp_tot = sp_rows[0]["totals"]
        layers = len(sp_rows[0]["active_layers"])
        proj = int(sp_tot["projections"])
        if proj != layers * 12 * 64:
            raise ValueError(f"Projections mismatch for {key}")
        floor = int(sp_tot["retained_floor"])
        hits = int(sp_tot["hits"])
        waste = int(sp_tot["waste"])
        full_waste = int(sp_tot["full_waste"])
        if int(sp_tot["full_hits"]) != int(a_tot["covered"]):
            raise ValueError("full_hits does not match covered total")
        if full_waste != int(a_tot["wasted"]):
            raise ValueError("full_waste does not match wasted total")
        if not (floor <= hits and waste <= full_waste):
            raise ValueError(f"Sparse floor/waste invariant failed for {key}")
        d_h = int(c["sum_delta_covered"])
        lo_h, hi_h = c["delta_covered_ci95"]
        d_w = int(c["sum_delta_wasted"])
        lo_w, hi_w = c["delta_wasted_ci95"]
        ci_h = f"{d_h:,} [{lo_h:,.0f}, {hi_h:,.0f}]"
        ci_w = f"{d_w:,} [{lo_w:,.0f}, {hi_w:,.0f}]"
        wins = int(c["wins"])
        if not (0 <= wins <= 12):
            raise ValueError(f"Wins out of range for {key}")
        r1.append([label, int(s_tot["covered"]), int(s_tot["wasted"]), int(a_tot["covered"]), int(a_tot["wasted"]), ci_h, ci_w, wins])
        calls = proj
        r2.append([label, int(t["feedback_covered"]), int(t["feedback_wasted"]), layers, calls, floor, hits, waste])
    return {"New windows | Selective H": r1, "Transferred controls | Paced H": r2}


def staging_utility_scores(utility, cross):
    u, t = utility["policies"], cross["policies"]
    policies = (u["exact"], u["mass_guard"], t["math:exact"], t["math:mass_guard"], t["code:exact"], t["code:mass_guard"])
    pairs = [(b, c) for b in (25, 50) for c in (0, 1, 2, 5, 10, 20)]
    for p in policies:
        if len(p["records"]) != 12:
            raise ValueError("expected 12 records per policy")
    rows = []
    for i, (b, c) in enumerate(pairs):
        row = [f"{b / 100:.2f}", f"{c / 100:.2f}"]
        g_key = "d_max_net_f025" if b == 25 else "c_max_net_f050"
        for p in policies:
            r = p["records"][i]
            if len(r["per_span"]) != 12 or r["benefit"] != b or r["cost"] != c:
                raise ValueError("invalid record shape or benefit/cost")
            if not (r["test_bound"] <= r["test_actual"] and 0 <= r["train_bound"] <= r["train_actual"]):
                raise ValueError("bound invariant failed")
            g = p["globals"][g_key]
            baseline = b * g["covered"] - 100 * g["wasted"] - c * g["projections"]
            if baseline != r["global_actual"]:
                raise ValueError("global baseline mismatch")
            if r["global_or_off"] != max(0, baseline):
                raise ValueError("global_or_off does not match max(0, baseline)")
            totals = r["totals"]
            net = b * totals["hits"] - 100 * totals["waste"] - c * totals["projections"]
            if net != r["test_actual"]:
                raise ValueError("test actual mismatch")
            row.append(f"{(net - max(0, baseline)) / 100:,.2f}")
        rows.append(row)
    return {"Benefit | Cost | Wiki Original": rows}


def _is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _check_guard_run(run, benefit, cost, limit, layer_limit, demands):
    if not isinstance(run, dict):
        raise ValueError("run must be a dict")
    if (limit is not None and not _is_int(run.get("limit"))) or "limit" not in run or run["limit"] != limit:
        raise ValueError("run limit mismatch")
    if layer_limit is not None:
        if not _is_int(run.get("layer_limit")) or run["layer_limit"] != layer_limit:
            raise ValueError("run layer_limit mismatch")
    elif "layer_limit" in run:
        raise ValueError("unexpected layer_limit")
    spans = run.get("per_span")
    if not isinstance(spans, list) or len(spans) != 12:
        raise ValueError("per_span must be list of 12")
    base_keys = {"hits", "waste", "projections", "demand", "j100", "min_j100", "clipped", "stopped"}
    layer_keys = {"retired", "min_layer_j100"}
    exp_keys = base_keys | layer_keys if layer_limit is not None else base_keys
    tot = {k: 0 for k in ("hits", "waste", "projections", "demand", "j100", "clipped", "stopped")}
    if layer_limit is not None:
        tot["retired"] = 0
    min_j100 = None
    min_layer_j100 = None
    neg_spans = 0
    out_demands = []
    for s in spans:
        if not isinstance(s, dict) or set(s.keys()) != exp_keys:
            raise ValueError("invalid span keys")
        for k in exp_keys:
            if not _is_int(s[k]):
                raise ValueError("span field must be int")
        h, w, pr, d, j, mj, cl, st = (s["hits"], s["waste"], s["projections"], s["demand"], s["j100"], s["min_j100"], s["clipped"], s["stopped"])
        if min(h, w, pr, d, cl) < 0 or st not in (0, 1) or w > d // 20:
            raise ValueError("span count bounds violated")
        if j != benefit * h - 100 * w - cost * pr:
            raise ValueError("j100 mismatch")
        if mj > min(0, j) or (limit is not None and mj < -100 * limit):
            raise ValueError("min_j100 out of bounds")
        if layer_limit is not None:
            ret, mlj = s["retired"], s["min_layer_j100"]
            if not (0 <= ret <= 39) or not (-100 * layer_limit <= mlj <= 0):
                raise ValueError("layer guard bounds violated")
            tot["retired"] += ret
            min_layer_j100 = mlj if min_layer_j100 is None else min(min_layer_j100, mlj)
        for k in ("hits", "waste", "projections", "demand", "j100", "clipped", "stopped"):
            tot[k] += s[k]
        min_j100 = mj if min_j100 is None else min(min_j100, mj)
        if j < 0:
            neg_spans += 1
        out_demands.append(d)
    exp_tot = dict(tot)
    exp_tot["min_j100"] = min_j100
    exp_tot["negative_spans"] = neg_spans
    if layer_limit is not None:
        exp_tot["min_layer_j100"] = min_layer_j100
    for k, v in exp_tot.items():
        if k not in run or not _is_int(run[k]) or run[k] != v:
            raise ValueError(f"total mismatch for {k}")
    if demands is not None:
        if not isinstance(demands, list) or len(demands) != 12 or any(not _is_int(x) for x in demands):
            raise ValueError("invalid demands")
        if out_demands != demands:
            raise ValueError("demands mismatch")
    return out_demands


def staging_guard_runs(report):
    if not isinstance(report, dict) or not isinstance(report.get("policies"), dict):
        raise ValueError("report must contain a policies dict")
    policies = report["policies"]
    groups = (
        ("Wiki", ("wiki:exact", "wiki:mass_guard")),
        ("Transfer", ("math:exact", "math:mass_guard", "code:exact", "code:mass_guard")),
    )
    expected_keys = {k for _, ks in groups for k in ks}
    if set(policies.keys()) != expected_keys:
        raise ValueError("unexpected policy keys")

    expected_prices = {(b, c) for b in (25, 50) for c in (0, 1, 2, 5, 10, 20)}
    expected_limits = (None, 3, 10, 30)
    expected_layer_limits = (2, 3, 5, 10)

    policy_records = {}
    for key, records in policies.items():
        if not isinstance(records, list) or len(records) != 12:
            raise ValueError("policy must have 12 records")
        seen_prices = set()
        parsed_recs = []
        for rec in records:
            if not isinstance(rec, dict):
                raise ValueError("record must be a dict")
            benefit = rec.get("benefit")
            cost = rec.get("cost")
            if not (_is_int(benefit) and _is_int(cost)) or (benefit, cost) not in expected_prices:
                raise ValueError("invalid benefit/cost pair")
            if (benefit, cost) in seen_prices:
                raise ValueError("duplicate benefit/cost pair")
            seen_prices.add((benefit, cost))

            runs = rec.get("runs")
            if not isinstance(runs, list) or len(runs) != 4:
                raise ValueError("runs must be a list of length 4")
            layer_limits = rec.get("layer_limits")
            if not isinstance(layer_limits, list) or len(layer_limits) != 4:
                raise ValueError("layer_limits must be a list of length 4")

            demands = None
            parsed_runs = []
            for run, lim in zip(runs, expected_limits):
                demands = _check_guard_run(run, benefit, cost, lim, None, demands)
                parsed_runs.append(run)

            parsed_locals = []
            for lrun, llim in zip(layer_limits, expected_layer_limits):
                demands = _check_guard_run(lrun, benefit, cost, 10, llim, demands)
                parsed_locals.append(lrun)

            parsed_recs.append((parsed_runs, parsed_locals))
        policy_records[key] = parsed_recs

    replay_rows = []
    layer_rows = []
    for label, keys in groups:
        group_recs = [rec for k in keys for rec in policy_records[k]]

        for idx, limit in enumerate(expected_limits):
            neg_runs = 0
            neg_spans = 0
            stopped = 0
            min_m = None
            higher = 0
            lower = 0
            for runs, _ in group_recs:
                base_j = runs[0]["j100"]
                run = runs[idx]
                if run["j100"] < 0:
                    neg_runs += 1
                neg_spans += run["negative_spans"]
                stopped += run["stopped"]
                m = run["min_j100"]
                min_m = m if min_m is None or m < min_m else min_m
                if run["j100"] > base_j:
                    higher += 1
                elif run["j100"] < base_j:
                    lower += 1
            min_str = "0.00" if min_m is None else f"{min_m / 100:,.2f}"
            lim_label = "Off" if limit is None else limit
            replay_rows.append([label, lim_label, neg_runs, neg_spans, stopped, min_str, higher, lower])

        for idx, llim in enumerate(expected_layer_limits):
            neg_cells = 0
            neg_spans = 0
            retired_sum = 0
            min_g = None
            min_l = None
            better = 0
            worse = 0
            for runs, locals_ in group_recs:
                ref_j = runs[2]["j100"]
                lrun = locals_[idx]
                if lrun["j100"] < 0:
                    neg_cells += 1
                neg_spans += lrun["negative_spans"]
                retired_sum += lrun["retired"]
                g = lrun["min_j100"]
                local_min = lrun["min_layer_j100"]
                min_g = g if min_g is None or g < min_g else min_g
                min_l = local_min if min_l is None or local_min < min_l else min_l
                if lrun["j100"] > ref_j:
                    better += 1
                elif lrun["j100"] < ref_j:
                    worse += 1
            g_str = "0.00" if min_g is None else f"{min_g / 100:.2f}"
            l_str = "0.00" if min_l is None else f"{min_l / 100:.2f}"
            layer_rows.append([label, llim, neg_cells, neg_spans, retired_sum, g_str, l_str, better, worse])

    return {
        "Replay set | Limit | Negative totals": replay_rows,
        "Layer guard | Local limit | Negative totals": layer_rows,
    }


def _validate_span_stats(stats, label, benefit, cost, demand_ref, proj_max):
    req_keys = {"hits", "waste", "projections", "demand", "j100", "negative"}
    if not isinstance(stats, dict) or set(stats.keys()) != req_keys:
        raise ValueError(f"{label}: invalid stats keys")
    for k, v in stats.items():
        if not _is_int(v) or (v < 0 and k != "j100"):
            raise ValueError(f"{label}: invalid int or utility {k}")
    hits, waste, proj, dem = stats["hits"], stats["waste"], stats["projections"], stats["demand"]
    neg, j100 = stats["negative"], stats["j100"]
    if dem != demand_ref or neg > 12 or hits > dem or hits + waste > 3 * proj or 20 * waste > dem:
        raise ValueError(f"{label}: demand or span invariant failed")
    if proj > proj_max:
        raise ValueError(f"{label}: projections exceed limit")
    if j100 != benefit * hits - 100 * waste - cost * proj:
        raise ValueError(f"{label}: j100 mismatch")


def _validate_controls(entry, base, skip_stats):
    if not isinstance(entry, dict):
        raise ValueError("entry must be a dict")
    ctrl = entry.get("controls")
    req_keys = {
        "mask_hits",
        "mask_waste",
        "limited",
        "open_pending100",
        "open_resolved100",
        "limited_pending100",
        "limited_resolved100",
    }
    if not isinstance(ctrl, dict) or set(ctrl.keys()) != req_keys:
        raise ValueError(
            f"controls: invalid keys {sorted(set(ctrl) ^ req_keys) if isinstance(ctrl, dict) else 'missing'}"
        )
    for k in (
        "mask_hits",
        "mask_waste",
        "open_pending100",
        "open_resolved100",
        "limited_pending100",
        "limited_resolved100",
    ):
        if not _is_int(ctrl[k]):
            raise ValueError(f"controls: {k} invalid integer")
    if ctrl["mask_hits"] < 0 or ctrl["mask_waste"] < 0:
        raise ValueError("controls: mask counts must be nonnegative")
    if (
        20 * ctrl["mask_waste"] > base["demand"]
        or ctrl["mask_hits"] > base["demand"]
        or ctrl["mask_hits"] + ctrl["mask_waste"] > 3 * base["projections"]
    ):
        raise ValueError("controls: mask demand or capacity invariant failed")
    if not (ctrl["open_pending100"] <= ctrl["open_resolved100"] <= 0):
        raise ValueError("controls: open pending/resolved invariant failed")
    if not (ctrl["limited_pending100"] <= ctrl["limited_resolved100"] <= 0) or ctrl["limited_pending100"] < -1000:
        raise ValueError("controls: limited pending or resolved invariant failed for reserve -1000")
    b, c = entry["benefit"], entry["cost"]
    _validate_span_stats(ctrl["limited"], "controls.limited", b, c, base["demand"], base["projections"])
    for mode, j100, neg, res in (
        ("open", skip_stats["j100"], skip_stats["negative"], ctrl["open_resolved100"]),
        ("limited", ctrl["limited"]["j100"], ctrl["limited"]["negative"], ctrl["limited_resolved100"]),
    ):
        if (
            (j100 < 0 and not neg)
            or (neg and res >= 0)
            or j100 < neg * res
        ):
            raise ValueError(f"controls: {mode} negative utility invariant failed")
    return ctrl


def _admission_controls(groups, policies):
    rows = []
    stages = (
        ("Mask", 1, None, None),
        ("Erase", 2, None, None),
        ("Skip", 3, "open_pending100", "open_resolved100"),
        ("Limit", 4, "limited_pending100", "limited_resolved100"),
    )
    for group_name, keys in groups:
        ladder, controls = [], []
        for key in keys:
            for entry in policies[key]:
                base, skip = entry["baseline"], entry["by_window"]["8"]
                ctrl = _validate_controls(entry, base, skip)
                b, c = entry["benefit"], entry["cost"]
                ladder.append((
                    base["j100"],
                    b * ctrl["mask_hits"] - 100 * ctrl["mask_waste"] - c * base["projections"],
                    b * skip["hits"] - 100 * skip["waste"] - c * base["projections"],
                    skip["j100"],
                    ctrl["limited"]["j100"],
                ))
                controls.append(ctrl)
        for stage_name, i, p_key, r_key in stages:
            hi = sum(1 for row in ladder if row[i] > row[i - 1])
            lo = sum(1 for row in ladder if row[i] < row[i - 1])
            tied = len(ladder) - hi - lo
            neg = sum(1 for row in ladder if row[i] < 0)
            p_val = f"{min(c[p_key] for c in controls) / 100:.2f}" if p_key else "—"
            r_val = f"{min(c[r_key] for c in controls) / 100:.2f}" if r_key else "—"
            rows.append([group_name, stage_name, f"{hi}/{tied}/{lo}", neg, p_val, r_val])
    return rows


def staging_admission_runs(report):
    WINDOWS = (0, 1, 4, 8, 16, 64)
    FOUR_KEYS = ("hits", "waste", "projections", "demand")
    SCHEMA = "luckyroute.staging_admission.replay.v1"
    if not isinstance(report, dict):
        raise ValueError("report must be a dict")
    if report.get("schema") != SCHEMA or report.get("windows") != list(WINDOWS):
        raise ValueError("report schema or windows mismatch")
    policies = report.get("policies")
    if not isinstance(policies, dict):
        raise ValueError("report must contain a policies dict")
    groups = (("Wiki", ("wiki:exact", "wiki:mass_guard")), ("Transfer", ("math:exact", "math:mass_guard", "code:exact", "code:mass_guard")))
    if set(policies.keys()) != {k for _, ks in groups for k in ks}:
        raise ValueError("unexpected policy keys")
    expected_prices = {(b, c) for b in (25, 50) for c in (0, 1, 2, 5, 10, 20)}
    win_labels = ["Always"] + [str(w) for w in WINDOWS]
    parsed = {}
    for key, entries in policies.items():
        if not isinstance(entries, list) or len(entries) != 12:
            raise ValueError(f"{key}: expected 12 entries")
        seen_prices = set()
        rows = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{key}: entry must be a dict")
            b, c = entry.get("benefit"), entry.get("cost")
            if not (_is_int(b) and _is_int(c)) or (b, c) not in expected_prices or (b, c) in seen_prices:
                raise ValueError(f"{key}: invalid or duplicate price")
            seen_prices.add((b, c))
            goo = entry.get("global_or_off")
            if not _is_int(goo) or goo < 0:
                raise ValueError(f"{key}: global_or_off must be int")
            base = entry.get("baseline")
            by_win = entry.get("by_window")
            if not isinstance(base, dict) or not isinstance(by_win, dict) or set(by_win.keys()) != {str(w) for w in WINDOWS}:
                raise ValueError(f"{key}: invalid baseline or by_window")
            for st in (base, *by_win.values()):
                if not isinstance(st, dict) or set(st.keys()) != set(FOUR_KEYS) | {"j100", "negative"}:
                    raise ValueError(f"{key}: invalid stats keys")
                for k, v in st.items():
                    if not _is_int(v) or (v < 0 and k != "j100"):
                        raise ValueError(f"{key}: invalid integer count or utility {k}")
                if st["negative"] > 12 or st["hits"] + st["waste"] > 3 * st["projections"] or st["hits"] > st["demand"] or 20 * st["waste"] > st["demand"]:
                    raise ValueError(f"{key}: span invariant failed")
                if st["j100"] != b * st["hits"] - 100 * st["waste"] - c * st["projections"]:
                    raise ValueError(f"{key}: j100 mismatch")
            rows.append((goo, base, by_win))
        parsed[key] = rows
    out_rows = []
    for group_name, keys in groups:
        for label in win_labels:
            hi = ti = lo = gt_goo = neg_tot = neg_spans = 0
            sum_base_proj = sum_new_proj = net_hits = 0
            diffs = []
            for key in keys:
                for goo, base, by_win in parsed[key]:
                    cur = base if label == "Always" else by_win[label]
                    if cur["demand"] != base["demand"] or cur["projections"] > base["projections"]:
                        raise ValueError(f"{key}: demand or projections invariant failed")
                    bj, cj = base["j100"], cur["j100"]
                    if cj > bj:
                        hi += 1
                    elif cj == bj:
                        ti += 1
                    else:
                        lo += 1
                    if cj > goo:
                        gt_goo += 1
                    if cj < 0:
                        neg_tot += 1
                    neg_spans += cur["negative"]
                    sum_base_proj += base["projections"]
                    sum_new_proj += cur["projections"]
                    net_hits += cur["hits"] - base["hits"]
                    diffs.append(cj - bj)
            saved = f"{100.0 * (1.0 - sum_new_proj / sum_base_proj):.2f}%" if sum_base_proj else "0.00%"
            worst = f"{min(diffs) / 100:,.2f}"
            best = f"{max(diffs) / 100:,.2f}"
            out_rows.append([group_name, label, f"{hi}/{ti}/{lo}", gt_goo, neg_tot, neg_spans, saved, f"{net_hits:+,d}", worst, best])
    return {
        "Projection gate | Prior blocks | Higher / tied / lower": out_rows,
        "Admission control | Step | Higher / tied / lower": _admission_controls(groups, policies),
    }


def tables(directory):
    def report(name):
        return json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))

    md = epochs(report("epochs_summary"), report("partition_effects"))
    md.update(budgets(report("epoch_cache")["traces"]))
    restored, reads = restoration(*(report(k)["traces"] for k in ("cache_restore", "strict_cache", "marked_cache")))
    md.update(restored)
    md.update(rolling(report("rolling")["traces"]))
    credit, cap, allocated = pinning(report("pin_curve"), report("pin_priority"))
    md.update(credit)
    observed, savings = physical(*(report(name) for name in (
        "pin_serving_summary", "interval_guard", "eviction_forecast", "eviction_intervals")))
    md.update(observed)
    md.update(rolling_quality(report("rolling_summary")))
    md.update(timed_evictions(report("ranked_summary"), report("rank_equivalence")))
    md.update(rank_positions(report("ranked_summary"),report("rank_positions")))
    md.update(substitutes(report("substitute_summary")))
    md.update(priority_results(report("victim_order_summary")))
    md.update(eviction_controls(report("eviction_controls")))
    md.update(staging_development(report("staging_development")))
    md.update(staging_economics(report("staging_audit"),report("staging_layers")))
    md.update(staging_transfer(report("staging_summary"), report("staging_transfer")))
    md.update(staging_utility_scores(report("staging_utility"), report("staging_cross")))
    md.update(staging_guard_runs(report("staging_guard")))
    md.update(staging_admission_runs(report("staging_admission")))
    local = quota_table(report("layer_quota_summary"), report("eviction_duration"))
    md["Layer limits | Saved"] = local
    realized = attainable(report("savings_summary"))
    md["Reference sample | Limit"] = realized
    new, actual, costs = forecast_tables(report("forecast_serving_summary"), report("eviction_duration"))
    md.update(new)
    rent = rent_table(report("rent_summary"),report("victim_order_summary"))
    md["Displacement price | Misses"] = rent
    return {
        "LUCKYROUTE_METHODOLOGY_VNEXT.md": md,
        "paper/strict_restoration.tex": {"results": reads},
        "paper/credit_capacity.tex": {"capacity": cap, "allocation": allocated, "savings": savings,
                                      "ranked": actual, "prices": costs, "prices21": rent,
                                      "realized": realized, "quotas": local},
    }


def refresh(source, specs, *, tex=False):
    lines = source.split("\n")
    for header, rows in specs.items():
        if tex:
            matches = [i for i, s in enumerate(lines) if s.strip() == r"\label{tab:" + header + "}"]
        else:
            matches = [i for i, s in enumerate(lines) if s.startswith("| "+header)]
        if len(matches) != 1:
            raise ValueError(f"expected one table matching {header!r}, found {len(matches)}")
        start = matches[0]
        if tex:
            stop = lines.index(r"\end{tabular}", start)
            first = lines.index(r"\midrule", start, stop)+1
            end = lines.index(r"\bottomrule", first, stop)
            body = [i for i in range(first, end) if not lines[i].startswith(r"\addlinespace")]
        else:
            end = start+2
            while end < len(lines) and lines[end].startswith("|"):
                end += 1
            body = range(start+2, end)
            for i in (start, start+1):
                if (lines[i].count("|") != len(rows[0])+1 or
                        (i > start and ("-" not in lines[i] or lines[i].strip("-| :")))):
                    raise ValueError(f"invalid header for {header!r}")
        if len(body) != len(rows):
            raise ValueError(f"row count for {header!r} is {len(body)}, expected {len(rows)}")
        for i, row in zip(body, rows):
            width = lines[i].count("&")+1 if tex else lines[i].count("|")-1
            if len(row) != width:
                raise ValueError(f"column count for {header!r} at line {i+1} is {width}, expected {len(row)}")
            fields = values(row)
            lines[i] = " & ".join(fields)+r"\\" if tex else "| "+" | ".join(fields)+" |"
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify without writing (default)")
    mode.add_argument("--write", action="store_true", help="replace the numeric table rows")
    args = parser.parse_args()
    changes = {}
    reports = tables(ROOT / "benchmarks/results")
    for filename, specs in reports.items():
        path = ROOT / "docs" / filename
        source = path.read_text(encoding="utf-8")
        updated = refresh(source, specs, tex=path.suffix == ".tex")
        if updated != source:
            changes[path] = updated
    if changes and not args.write:
        raise SystemExit("Stale cache tables in " + ", ".join(p.name for p in changes))
    for path, updated in changes.items():
        atomic_write_text(path, updated)
    print(f"Checked {sum(map(len, reports.values()))} replay tables in {len(reports)} documents.")


if __name__ == "__main__":
    main()
