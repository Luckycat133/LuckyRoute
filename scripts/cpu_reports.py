#!/usr/bin/env python3
"""Rebuild independent CPU results in isolated files and check every JSON value.

The shell entry point handles the dependent calibration steps first.
Set LUCKYROUTE_REPLAY_JOBS to a positive integer to opt into parallel
replays. No background work survives a failed validation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def reports(directory):
    """Report name, producing script and any extra command-line arguments."""
    return (
        ('verification_oracle', 'audit_verification_oracle'),
        ('deferred', 'audit_deferred'),
        ('online_cover', 'audit_online_cover'),
        ('mixture_oracle', 'audit_mixture_oracle'),
        ('paid_curve', 'audit_paid_curve'),
        ('placement_transfer', 'replay_placement_transfer'),
        ('transfer_guard', 'replay_transfer_guard', '--validation', 'artifacts/transfer_validation.npz'),
        ('transfer_stress', 'replay_transfer_stress'),
        ('subset_priority', 'replay_subset_priority'),
        ('verification_summary', 'summarize_verification'),
        ('quality_summary', 'summarize_quality'),
        ('family_quality_summary', 'summarize_family_quality'),
        ('dispatch_summary', 'bench_dispatch'),
        ('suffix_summary', 'summarize_suffix'),
        ('verifier_calls', 'audit_suffix_calls'),
        ('epochs_summary', 'audit_epochs'),
        ('partition_effects', 'audit_partition_effects'),
        ('epoch_cache', 'replay_epoch_cache'),
        ('cache_restore', 'replay_cache_restore'),
        ('strict_cache', 'replay_strict_cache'),
        ('marked_cache', 'replay_marked_cache'),
        ('rolling', 'replay_rolling'),
        ('pin_curve', 'replay_pin_curve'),
        ('pin_priority', 'audit_pin_priority'),
        ('rolling_summary', 'summarize_rolling'),
        ('partition_summary', 'summarize_partition_tasks'),
        ('pin_serving_summary', 'summarize_pin_serving'),
        ('forecast_serving_summary', 'summarize_forecast_serving'),
        ('rank_equivalence', 'audit_rank_equivalence'),
        ('ranked_summary', 'summarize_ranked_serving'),
        ('victim_order_summary', 'summarize_victim_order'),
        ('rent_summary', 'replay_rent'),
        ('rank_positions', 'audit_rank_positions'),
        ('ranked_identity', 'audit_ranked_identity'),
        # Omit uncollected prospective plan summaries (entry, entry_replay, startup, renewal) until inputs exist.
        ('eviction_duration', 'replay_eviction_duration', '--table', directory/"eviction_duration_fit.json"),
        ('interval_guard', 'replay_interval_guard'),
        ('eviction_forecast', 'replay_eviction_forecast'),
        ('eviction_intervals', 'audit_eviction_intervals'),
        ('eviction_controls', 'replay_eviction_controls'),
        ('savings_summary', 'audit_savings'),
        ('layer_quota_summary', 'replay_layer_quota'),
        ('transfer_quality_summary', 'summarize_transfer_quality'),
        ('history_development', 'replay_history'),
        ('staging_development', 'replay_staging'),
        ('staging_audit', 'audit_staging'),
        ('staging_layers', 'replay_staging_layers'),
        ('staging_summary', 'summarize_staging'),
        ('staging_transfer', 'audit_staging_transfer'),
        ('staging_utility', 'replay_staging_utility'),
        ('staging_cross', 'replay_staging_cross'),
        ('staging_guard', 'replay_staging_guard'),
        ('staging_admission', 'replay_staging_admission'),
        ('committed_replay', 'replay_committed'),
        ('tree_history', 'replay_tree_history'),
        ('history_summary', 'summarize_history'),
        ('lookahead_summary', 'replay_lookahead'),
        ('lookahead_audit', 'audit_lookahead'),
        ('routing_state_summary', 'summarize_routing_state'),
        ('numeric_summary', 'summarize_numeric'),
        ('counterbalanced_summary', 'summarize_counterbalanced'),
        ('code_summary', 'summarize_code'),
        # Omit uncollected prospective plan summaries (budget, code_checks) until inputs exist.
        ('substitute_summary', 'summarize_substitutes', '--recorded-runtime'),
        ('prior_summary', 'summarize_prior_serving'),
        ('serving_initialization', 'audit_serving_start'),
        ('task_rates', 'audit_task_rates'),
        ('score_sensitivity', 'audit_score_sensitivity'),
        ('priced_replay', 'replay_priced'),
        ('priced_quality_summary', 'summarize_priced'),
        ('price_game', 'audit_price_game'),
        ('continuous_game', 'audit_continuous_game'),
        ('priced_optimum', 'audit_priced_optimum'),
        ('continuation_replay', 'replay_continuation'),
        ('continuation_summary', 'summarize_continuation'),
        ('paired_price', 'audit_paired_price'),
        ('advice_replay', 'replay_advice'),
        ('mass_rounding', 'replay_mass_rounding'),
        ('capped_replay', 'replay_capped'),
        ('rounding_summary', 'summarize_rounding'),
        ('projection_replay', 'replay_projection'),
        ('projection_summary', 'summarize_projection'),
        ('advice_dispatch_summary', 'check_advice_metal'),
    )


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def compare(actual, expected, *, ignore=(), tolerance=1e-8):
    """Compare JSON documents without treating booleans as numeric measurements."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected a nonnegative finite tolerance")
    ignored = set(ignore)

    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            left, right = a.keys()-ignored, b.keys()-ignored
            if left != right:
                raise ValueError(f"key mismatch at {path}: {sorted(left ^ right)}")
            for key in sorted(left):
                visit(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                raise ValueError(f"length mismatch at {path}: {len(a)} vs {len(b)}")
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, f"{path}[{i}]")
        elif type(a) in (int, float) and type(b) in (int, float):
            if not (math.isfinite(a) and math.isfinite(b)) or abs(a-b) > tolerance:
                raise ValueError(f"numeric mismatch at {path}: {a} vs {b} (tol={tolerance})")
        elif type(a) is not type(b) or a != b:
            raise ValueError(f"value mismatch at {path}: {a!r} vs {b!r}")

    visit(*(json.loads(Path(p).read_bytes(), object_pairs_hook=_unique)
            for p in (actual, expected)), "$")


def run(directory, jobs):
    """One subprocess per independent result, with bounded concurrency."""
    if type(jobs) is not int or jobs < 1:
        raise ValueError("LUCKYROUTE_REPLAY_JOBS must be a positive integer")
    directory = directory.resolve()
    pending = list(reports(directory))
    if jobs > 1:
        priority = {'eviction_controls': 0, 'savings_summary': 1}
        pending.sort(key=lambda item: (priority.get(item[0], 2),))
    outputs = [directory/(name+".json") for name, *_ in pending]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        raise ValueError("expected a fresh output path for every report")
    logs = directory/"replay_logs"
    logs.mkdir()
    pending.reverse()
    running = {}
    try:
        while pending or running:
            while pending and len(running) < jobs:
                name, producer, *args = pending.pop()
                print(f"Checking {name}", flush=True)
                command = [sys.executable, ROOT/"scripts"/(producer+".py"),
                           *args, "--out", directory/(name+".json")]
                with (logs/name).open("xb") as log:
                    running[name] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            ready = [key for key, child in running.items() if child.poll() is not None]
            if not ready:
                time.sleep(.05)
            for name in ready:
                code = running.pop(name).wait()
                if code:
                    print((logs/name).read_text(errors="replace"), file=sys.stderr)
                    raise RuntimeError(f"{name}: producer exited {code}")
                compare(directory/(name+".json"), ROOT/"benchmarks/results"/(name+".json"))
                print(f"Verified {name}", flush=True)
    finally:
        for child in running.values():
            if child.poll() is None:
                child.terminate()
        for child in running.values():
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    check = action.add_parser("compare")
    check.add_argument("actual", type=Path)
    check.add_argument("expected", type=Path)
    check.add_argument("ignored")
    check.add_argument("tol", type=float)
    replay = action.add_parser("replay")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--jobs", type=int, default=os.environ.get("LUCKYROUTE_REPLAY_JOBS", "1"))
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.actual, args.expected, ignore=filter(None, args.ignored.split(",")), tolerance=args.tol)
        return

    def interrupted(signum, frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, interrupted)
    run(args.directory, args.jobs)


if __name__ == "__main__":
    main()
