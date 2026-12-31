#!/usr/bin/env python3
"""Replay rent-guard policies on measured reference requests and priorities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import interval_guard, layer_quota, victim_order as order
from luckyroute._safety import atomic_write_text
from luckyroute.rent_guard import RentGuard
from scripts import bench_victim_order as study, summarize_victim_order as svo

QUOTA_PATH = ROOT / "artifacts/layer_quota.json"
QUOTA_SHA256 = "eab98ff668b2ec8f303e3a298bca402b56cd7abd6adb2b02fe4c03601f8ad236"
MODES = ("full", "occupancy_only", "fixed", "discount", "wide")


class _RentAdapter:
    def __init__(self, initial, caps, limit, mode):
        self._guard = RentGuard(initial, caps, limit, mode=mode)

    def caches(self, layer):
        return self._guard.caches(layer)

    def decide(self, layer, demand, victims, prior_values, ids, last):
        return self._guard.visit(layer, demand, victims, prior_values=prior_values, reference_survivors=ids).visit


class _DiscountAdapter:
    def __init__(self, initial, caps, limit):
        self._guard = interval_guard.IntervalGuard(initial, caps, limit)

    def caches(self, layer):
        return self._guard.caches(layer)

    def decide(self, layer, demand, victims, prior_values, ids, last):
        _, ref = self._guard.caches(layer)
        costs, premium = order.prices(prior_values, ids, ref - demand - victims, "discount")
        return self._guard.visit(layer, demand, victims, values=costs, premium=premium)


class _WideAdapter:
    def __init__(self, initial, caps, limit, quotas):
        self._guard = interval_guard.IntervalGuard(initial, caps, limit)
        self._quotas = quotas

    def caches(self, layer):
        return self._guard.caches(layer)

    def decide(self, layer, demand, victims, prior_values, ids, last):
        actual, ref = self._guard.caches(layer)
        q = int(self._quotas[layer])
        costs = layer_quota.restrict(actual, ref, demand, victims, q, prior_values, last)
        step = self._guard.visit(layer, demand, victims, values=costs, premium=64)
        after, target = self._guard.caches(layer)
        if len(target - after) > q:
            raise ValueError("wide guard exceeded layer quota")
        return step


def _load_wide_quotas():
    raw = QUOTA_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != QUOTA_SHA256:
        raise ValueError("layer_quota.json digest mismatch")
    return json.loads(raw)["quotas"]["wide"]


def policy_factory(initial, caps, limit):
    wide_quotas = _load_wide_quotas()
    guards = {m: _RentAdapter(initial, caps, limit, m) for m in ("full", "occupancy_only", "fixed")}
    guards["discount"] = _DiscountAdapter(initial, caps, limit)
    guards["wide"] = _WideAdapter(initial, caps, limit, wide_quotas)
    return guards


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data, traces = svo.physical.read(args.input)
    plan = study.read_plan(pilot=args.pilot)
    result = svo.summarize(data, traces, plan, pilot=args.pilot,
                           policy_factory=policy_factory, methods=MODES, primary="full_minus_fixed")
    output = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + chr(10)
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")
