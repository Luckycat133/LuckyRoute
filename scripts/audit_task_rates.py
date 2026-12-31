#!/usr/bin/env python3
"""Descriptive accounting for the change in correct answers per minute.

Separate score, first response, length and remaining time per output token
by a symmetric two-factor identity applied twice. These are summaries of
paired observations, not independently manipulated effects.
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
from scripts import summarize_code as code, summarize_counterbalanced as gsm, summarize_prior_serving as prior


def decompose(base, candidate):
    """Given (successes, total seconds, first-text seconds, tokens) totals."""
    b, t, f, length = (Fraction(str(x)) for x in base)
    c, u, g, size = (Fraction(str(x)) for x in candidate)
    if min(b, c, f, g) < 0 or min(t, u, length, size) <= 0 or f > t or g > u:
        raise ValueError("invalid answer, timing or length totals")
    # Δ(xy) = mean(y) Δx + mean(x) Δy. Apply first to C*(1/T),
    # then to T = F + L*q. All arithmetic on the logged decimals is exact.
    q0, q1 = (t-f)/length, (u-g)/size
    factor = -30*(b+c)/(t*u)
    parts = dict(answers=30*(c-b)*(1/t+1/u),
                 first_text=factor*(g-f),
                 length=factor*(size-length)*(q1+q0)/2,
                 remaining=factor*(q1-q0)*(size+length)/2)
    total = 60*(c/u-b/t)
    if sum(parts.values()) != total:
        raise ArithmeticError("inconsistent decomposition")
    return {k: float(v) for k, v in dict(parts, total=total).items()}


def _pool(blocks):
    rows = [r for run in blocks for r in run["prompts"].values()]
    return (sum(r["score"]["correct"] for r in rows),
            sum(Fraction(str(r["total_s"])) for r in rows),
            sum(Fraction(str(r["ttft_ms"])) for r in rows)/1000,
            sum(r["completion_tokens"] for r in rows))


def describe(data, report, names=gsm.ARMS):
    """Inputs are the complete validated runs in randomized group order."""
    fixed, control, treatment = names
    arms = {name: [run for run in data["runs"] if run["mode"] == name] for name in names}
    out = {}
    for base, cand in ((control, treatment), (fixed, control), (fixed, treatment)):
        name = f"{cand}_vs_{base}"
        a, b = arms[base], arms[cand]
        if (len(a) != 12 or len(b) != 12
                or any(x["block"] != y["block"] or x["block"] != i
                       or list(x["prompts"]) != list(y["prompts"])
                       for i, (x, y) in enumerate(zip(a, b)))):
            raise ValueError("expected twelve matched groups in manifest order")
        parts = decompose(_pool(a), _pool(b))
        ref = report["paired_comparisons"][name]["correct_per_minute_diff"]
        if abs(parts["total"]-ref) > 1e-9:
            raise ValueError("does not reproduce the pooled comparison")
        omitted = [decompose(_pool(a[:i]+a[i+1:]), _pool(b[:i]+b[i+1:]))["total"]
                   for i in range(len(a))]
        out[name] = dict(components=parts, leave_one_group_out=omitted,
                         minimum=min(omitted), maximum=max(omitted))
    return out


def endpoint_check(data, names, threshold_mb=1024):
    """Exclude whole triplets in a retrospective influence check only.

    Endpoint change in system swap does not measure traffic or identify
    the process that caused it. The exclusion can depend on the policy.
    """
    from scripts.bench_vnext_e2e import parse_macos_swap_usage

    fixed, base, candidate = names
    if len(data["runs"]) != 36:
        raise ValueError("expected 12 groups")
    deltas, omitted, kept = [], [], []
    for group in range(12):
        rows = data["runs"][3*group:3*group+3]
        if {r["mode"] for r in rows} != set(names) or any(r["block"] != group for r in rows):
            raise ValueError("incomplete group")
        for row in rows:
            before, after = (row[name] for name in ("swap_before", "swap_after"))
            if any(parse_macos_swap_usage(s["raw"]) != s or s["used_mb"] is None
                   for s in (before, after)):
                raise ValueError("invalid swap snapshot")
            delta = round(after["used_mb"]-before["used_mb"], 2)
            if delta != row["swap_delta_mb"]:
                raise ValueError("swap delta disagrees with snapshots")
            deltas.append(delta)
        if max(deltas[-3:]) >= threshold_mb:
            omitted.append(group+1)
        else:
            kept.extend(rows)

    def pool(name):
        return _pool([row for row in kept if row["mode"] == name])
    diff = decompose(pool(base), pool(candidate))["total"] if kept else None
    return dict(threshold_mb=threshold_mb, omit_one_based=omitted, groups_left=len(kept)//3,
                min_delta_mb=min(deltas), max_delta_mb=max(deltas), filtered_rate_change=diff,
                primary=f"{candidate}_vs_{base}")


def adjust(tests):
    """Holm adjustment across the three randomized task-rate contrasts."""
    if set(tests) != {"programming", "arithmetic", "prior"}:
        raise ValueError("expected all three rate tests")
    p = {}
    for name, test in tests.items():
        n, r = test["assignments"], test["as_or_more_extreme"]
        if (n != 216 or type(r) is not int or not 2 <= r <= n or r % 2
                or r/n != test["p_two_sided"]):
            raise ValueError("invalid symmetric two-sided test")
        p[name] = Fraction(r, n)
    last = Fraction(0)
    result = {}
    for j, name in enumerate(sorted(p, key=p.get)):
        last = min(Fraction(1), max(last, (len(p)-j)*p[name]))
        result[name] = dict(raw=float(p[name]), holm=float(last))
    return result


def summarize(directory):
    halves = [json.loads((directory/f"numeric_half_{i}.json").read_text()) for i in range(2)]
    result = {"scope": "Descriptive, in correct answers per minute. First text includes reasoning. "
                       "Remaining time is divided by all output tokens. The deletion range "
                       "measures single-group influence and is not a confidence interval. "
                       "The Holm adjustment is a retrospective sensitivity check on the three "
                       "randomized rate contrasts. It does not apply to other tests or intervals. "
                       "For swap sensitivity only, remove whole groups with any endpoint increase of at "
                       "least 1024 MB. The filter is post-treatment and cannot recover a causal effect."}
    tests = {}
    result["swap_diagnostic"] = {}
    for key, module in (("arithmetic", gsm), ("programming", code), ("prior", prior)):
        data = json.loads((directory/module.study.OUTPUT.name).read_text())
        report = module.summarize(data, module.study.read_plan() if module is prior else halves)
        result[key] = describe(data, report, module.study.ARMS)
        result["swap_diagnostic"][key] = endpoint_check(data, module.study.ARMS)
        tests[key] = report["conditional_randomization"]
    result["sensitivity"] = adjust(tests)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=gsm.study.OUTPUT.parent)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(summarize(args.directory), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
