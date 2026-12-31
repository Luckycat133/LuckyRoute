#!/usr/bin/env python3
"""Verify instrumented verifier decisions independently on their native shortlists.

The replay uses neither the device snapshot nor scores from an alternative
trajectory. Comparisons between runs stop at the first differing input token.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import rejection_audit as audit
from luckyroute._safety import atomic_write_text
from scripts import capture_epochs as live

cap, W = live.cap, live.ep.WIDTH


@dataclass(frozen=True, eq=False)
class Call:
    """Fixed inputs, both reconstructed routes and one common commit."""
    native: np.ndarray
    first: np.ndarray
    reset: np.ndarray
    carry: np.ndarray
    kept: int


def _epoch(native, proposed):
    return np.concatenate([audit.recover(native[i:i+W], proposed[i:i+W], "prefix")
                           for i in range(0, len(native), W)])


def _changed(x, y):
    return int((x != y).any(axis=-1).sum())


def _extra(x, native):
    """Number of selected IDs outside that row's native top k."""
    return int((x[..., None] != native[..., None, :]).all(-1).sum())


def _cold(ids, residents):
    """One charge per distinct cold ID per layer per original invocation."""
    layer = np.arange(ids.shape[1])[:, None]
    mask = np.zeros_like(residents)
    mask[layer, ids] = True
    return int((mask & ~residents).sum())


def replay(cycles, block, mode, residents, *, collect=None):
    """Check all rows, including those that were subsequently discarded."""
    epoch, short = live.settings(mode)
    if (block.ndim != 4 or block.shape[0] != 3 or not block.size or block.dtype != np.uint16
            or residents.ndim != 2 or residents.dtype != np.bool_
            or block.shape[2] != residents.shape[0] or block.max() >= residents.shape[1]):
        raise ValueError("inconsistent mask, shortlist geometry or IDs")
    pos = cursor = crossed = from_prior = resets = rejects = 0
    units, fingerprints = [], []
    seen = [np.empty((0, *block.shape[2:]), block.dtype) for _ in range(2)]
    invocations = []
    costs = dict(first=0, call=0, epoch=0)
    for index, event in enumerate(cycles):
        if len(event["calls"]) != 1:
            raise ValueError("one backbone call per cycle required")
        n, kept = event["calls"][0], event["kept"]
        if (any(type(x) is not int for x in (n, kept, event["step"], event["position"],
                                              event["advance"], event["reject"]))
                or not 1 <= kept <= n <= (2 if short else W)
                or event["step"] != index or event["position"] != pos or event["advance"] != kept
                or event["sized"] is not False or event["reject"] != int(kept < n)
                or len(event["prefix"]) != kept
                or any(not re.fullmatch("[0-9a-f]{16}", x) for x in event["prefix"])):
            raise ValueError(f"invalid input record at step {index}")
        native, first, actual = block[:, cursor:cursor+n]
        if len(native) != n:
            raise ValueError("missing input rows")
        # Reconstruct from *proposals*, including the earlier committed ones.
        # Device snapshots instead store earlier *selected* IDs.
        prior = pos % W
        x, y = [np.concatenate((history, rows)) for history, rows in zip(seen, (native, first))]
        grouped = _epoch(x, y)[prior:]
        local = audit.recover(native, first, "prefix")
        if not np.array_equal(actual, grouped if epoch else local):
            raise ValueError(f"logged gate differs from independent {mode} replay at step {index}")
        if collect is not None:
            collect.append(Call(native, first, local, grouped, kept))
        for key, ids in zip(costs, (first, local, grouped)):
            costs[key] += _cold(ids, residents)
        if costs["first"] != costs["call"]:
            raise AssertionError("call-local recovery changed the cold union")
        retained = block[:, cursor:cursor+kept]
        units.append(retained)
        fingerprints.extend(event["prefix"])
        invocations.append(local[:kept])
        boundary = W-prior
        from_prior += _changed(grouped[:min(kept, boundary)], local[:min(kept, boundary)])
        resets += _changed(grouped[boundary:kept], local[boundary:kept])
        crossed += int(kept > boundary)
        rejects += event["reject"]
        pos += kept
        cursor += n
        begin = prior+kept-pos%W
        seen = [a[begin:prior+kept] for a in (x, y)]
    if not units or len(set(fingerprints)) != pos:
        raise ValueError("missing cycles or repeated prefix fingerprint")
    retained = np.concatenate(units, axis=1)
    native, first, actual = retained
    flat = _epoch(native, first)
    local = np.concatenate(invocations)
    if not np.array_equal(actual, flat if epoch else local):
        raise ValueError("unretained suffix leaked into accepted decisions")
    for begin in range(0, pos, W):
        sl = slice(begin, begin+W)
        if _cold(first[sl], residents) != _cold(flat[sl], residents):
            raise AssertionError("committed epoch cold union changed")
    if _changed(local, flat) != from_prior+resets:
        raise AssertionError("unaccounted boundary change")
    summary = dict(calls=len(units), verified=cursor, kept=pos, rejections=rejects,
                   unretained=cursor-pos, checked_layer_rows=cursor*block.shape[2],
                   crossing_kept=crossed, changed_before_boundary=from_prior,
                   changed_after_boundary=resets, changed_vs_singleton=_changed(actual, first),
                   substitutions_first=_extra(first, native), substitutions_call=_extra(local, native),
                   substitutions_epoch=_extra(flat, native),
                   cold_per_call_first=costs["first"], cold_per_call_local=costs["call"],
                   cold_per_call_epoch=costs["epoch"])
    return summary, fingerprints, retained


def compare(a, b):
    """On identical token prefixes, measure agreement and the role of packetization."""
    digests_a, rows_a, response_a = a
    digests_b, rows_b, response_b = b
    limit = min(len(digests_a), len(digests_b))
    n = next((i for i in range(limit) if digests_a[i] != digests_b[i]), limit)
    if not n:
        raise ValueError("mismatched first anchor")
    delta = (rows_a[:, :n] != rows_b[:, :n]).any(-1)
    choices = delta[2]
    identical = ~(delta[0] | delta[1])
    same_epoch = np.empty_like(identical)
    for i in range(0, n, W):
        sl = slice(i, i+W)
        same_epoch[sl] = np.logical_and.accumulate(identical[sl], axis=0)
    return dict(same_stream=int(response_a == response_b), common_inputs=n,
                paired_layer_rows=int(choices.size), native_changes=int(delta[0].sum()),
                proposal_changes=int(delta[1].sum()), decision_changes=int(choices.sum()),
                matched_epoch_histories=int(same_epoch.sum()),
                changed_with_matched_history=int((choices & same_epoch).sum()))


def totals(items):
    return {key: sum(row[key] for row in items.values()) for key in next(iter(items.values()))}


def load(path, mode, pilot=False, *, inspect_calls=None):
    with np.load(path, allow_pickle=False) as data:
        info, lists = json.loads(str(data["info"])), data["shortlists"]
    runtime, prompts, profiles = live.plan(pilot)
    saved = info["runtime"]
    hashes = runtime.pop("sha256")
    if (info["mode"] != mode or info["profile"] != live.ARM or info["profile_verified"] is not True
            or any(saved.get(k) != v for k, v in runtime.items())
            or any(saved["sha256"].get(k) != v for k, v in hashes.items())
            or any(not re.fullmatch("[a-f0-9]{64}", saved["sha256"].get(k, "")) for k in
                   ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
                    "config.json", "model.safetensors.index.json", "tokenizer.json"))
            or len(info["requests"]) != len(prompts) or lists.dtype != np.uint16
            or lists.ndim != 4 or lists.shape[0] != 3 or lists.shape[2:] != (cap.LAYERS, cap.K)
            or not lists.size or lists.max() >= cap.EXPERTS):
        raise ValueError(f"invalid {mode} manifest or geometry")
    residents = np.zeros((cap.LAYERS, cap.EXPERTS), dtype=bool)
    for i, ids in enumerate(json.loads(profiles)["profiles"][live.ARM]["logical_residents"]):
        residents[i, ids] = True
    ordinal = offset = 0
    results, retained = {}, {}
    for p, req in zip(prompts, info["requests"]):
        count, emitted = req["mtp_cycles"], req["mtp_tokens"]
        if (type(count) is not int or count < 1 or req["measured"] is not p.measured
                or type(emitted) is not int or not 0 < req["completion_tokens"] <= p.max_tokens
                or emitted-req["completion_tokens"] not in (0, 1)
                or not re.fullmatch("[a-f0-9]{16}", req["text_sha16"])):
            raise ValueError(f"invalid request data for {p.name}")
        part = info["cycles"][ordinal:ordinal+count]
        calls = [] if inspect_calls is not None and p.measured else None
        counts, prints, rows = replay(part, lists[:, offset:], mode, residents, collect=calls)
        if len(part) != count or not 0 <= counts["kept"]+1-emitted < part[-1]["kept"]:
            raise ValueError(f"inconsistent emission queue for {p.name}")
        if p.measured:
            results[p.name] = counts
            retained[p.name] = prints, rows, req["text_sha16"]
            if calls is not None:
                inspect_calls(p.name, calls, residents)
        ordinal += count
        offset += counts["verified"]
    if ordinal != len(info["cycles"]) or offset != lists.shape[1]:
        raise ValueError("extra data")
    return dict(totals=totals(results), prompts=results), retained, saved["sha256"], saved["versions"]


def summarize(directory=live.DEFAULT_DIR, pilot=False):
    modes, paired, raw, paths = {}, {}, {}, []
    runtime = None
    for mode in live.MODES:
        path = directory/f"epochs_{mode}.npz"
        paths.append(path)
        modes[mode], raw[mode], hashes, versions = load(path, mode, pilot)
        if runtime is not None and runtime != (hashes, versions):
            raise ValueError("policies must use the same checkpoint, server and code")
        runtime = hashes, versions
    for a, b in (("call", "call_short"), ("epoch", "epoch_short"),
                 ("call", "epoch"), ("call_short", "epoch_short")):
        rows = {p: compare(raw[a][p], raw[b][p]) for p in raw[a]}
        if a == "epoch" and totals(rows)["changed_with_matched_history"]:
            raise ValueError("epoch recovery disagrees at identical histories")
        paired[a+"_vs_"+b] = dict(totals=totals(rows), prompts=rows)
    return dict(pilot=pilot, modes=modes, pairs=paired, versions=versions,
                scope="Instrumented live gate IDs. Independent replay on fixed per-run inputs. "
                      "Per-call cold counts include discarded inputs and ignore physical retention. "
                      "Substitutions and boundary changes use retained inputs. Between-run counts "
                      "stop at the common token prefix. No latency or task quality inference.",
                sha256={p.name: live.numeric.digest(p.read_bytes()) for p in
                        paths+[Path(__file__), Path(audit.__file__)]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=live.DEFAULT_DIR)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(summarize(args.directory, args.pilot), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
