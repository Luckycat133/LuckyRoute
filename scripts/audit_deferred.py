#!/usr/bin/env python3
"""Can buying an earlier, still unpaid proposal close the score-floor gap?

At width eight the two online algorithms agree by induction on every block
with no outstanding cold proposal before the final row. Export all other
blocks using local expert names and the top k residents at each position.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.verification import required_cold, rerank_blocks
from luckyroute.verification_oracle import oracle
from scripts.audit_verification_oracle import REFERENCE, first_pass, masks_and_penalties

ARCHIVE = ROOT/"artifacts/deferred_choices.npz"
OPTIMUM = ROOT/"benchmarks/results/verification_oracle.json"
W, K = 8, 6


def costs(ids, hot):
    used = np.zeros((*ids.shape[:2], len(hot)), bool)
    np.put_along_axis(used, ids, True, axis=2)
    return (used.any(1) & ~hot).sum(1)


def exposed(first, chosen, hot):
    """Any still unpaid cold proposal that a later row can see."""
    paid = np.zeros((*first.shape[:2], len(hot)), bool)
    np.put_along_axis(paid, chosen, True, axis=2)
    covered = np.logical_or.accumulate(paid, axis=1) | hot
    return (~np.take_along_axis(covered, first, axis=-1))[:, :-1].any(axis=(1, 2))


def extract(path, archive, reference):
    keys = np.load(path, mmap_mode="r", allow_pickle=False)
    if keys.shape != (40, reference["positions"], 384) or keys.dtype != np.float32:
        raise ValueError("unexpected capture")
    digest = hashlib.sha256()
    cases, paid, plain = [], 0, 0
    for raw, hot, penalty, scale in zip(keys, *masks_and_penalties()):
        digest.update(hot.tobytes())
        digest.update(raw.tobytes())
        first = first_pass(raw, penalty, scale, K).reshape(-1, W, K)
        x = raw.reshape(-1, W, len(hot))
        now, later = (rerank_blocks(x, first, hot, p) for p in ("minimum", "deferred"))
        probe = exposed(first, now, hot)
        if np.any(now[~probe] != later[~probe]):
            raise AssertionError("an unscreened block changed")
        plain += int((~probe).sum())
        paid += int(costs(now[~probe], hot).sum())
        for i in np.flatnonzero(probe):
            # Every resident is free. Neither algorithm ever needs the
            # (k+1)-st resident. Preserve ID order when remapping ties.
            best = np.argsort(-np.where(hot, x[i], -np.inf), axis=1, kind="stable")[:, :K]
            pool = np.unique(np.concatenate([best, first[i]], axis=1)).astype(int)
            if not hot[best].all() or len(pool) > 2*K*W:
                raise ValueError("unexpected mask or residual width")
            cases.append((x[i][:, pool], hot[pool], np.searchsorted(pool, first[i])))
    if digest.hexdigest() != reference["keys_and_masks_sha256"] or not cases:
        raise ValueError("wrong or empty gate capture")
    # Pad with ineligible cold experts, which no proposal can reference.
    n = max(len(h) for _, h, _ in cases)
    z = np.zeros((len(cases), W, n), dtype="<f4")
    mask = np.zeros((len(cases), n), dtype=bool)
    first = np.zeros((len(cases), W, K), dtype=np.uint8)
    for i, (row, residents, ids) in enumerate(cases):
        z[i, :, :len(residents)], mask[i, :len(residents)], first[i] = row, residents, ids
    with archive.open("xb") as f:
        np.savez_compressed(f, keys=z, hot=mask, first=first, source=digest.hexdigest(),
                            common_blocks=plain, common_loads=paid)


def example(n, k=K):
    """Every elimination order in a 2n+1 row family of nested sets."""
    if type(n) is not int or not 1 <= n <= 7 or type(k) is not int or not 1 <= k <= 16:
        raise ValueError("bounded enumeration needs 1..7 choices and 1..16 slots")
    orders = np.array(list(permutations(range(k, k+n))))
    size = k+n+1
    z = np.zeros((len(orders), 2*n+1, size))
    z[:, :, :k-1] = 6
    z[:, 0, k-1] = 5
    z[:, 1:n+1, k-1] = 3
    z[:, 1+np.arange(n), k+np.arange(n)] = 2
    for row in range(n):
        z[np.arange(len(orders))[:, None], n+1+row, orders[:, row:]] = 2
    penalty = np.zeros(size)
    penalty[k-1], penalty[k:k+n] = 3, 1
    hot = penalty == 0
    first = np.argsort(-(z-penalty), axis=-1, kind="stable")[:, :, :k]
    online = rerank_blocks(z, first, hot, "deferred")
    loads = costs(online, hot)
    required = required_cold(z[:1], first[:1], hot, prefix=True)
    exact = oracle(z[0], first[0], hot, required[0], online[0])
    # The last alternative is visible and feasible at every challenge.
    witness = np.full(z.shape[:2], k-1)
    witness[:, n+1:] = orders[:, -1:]
    if (np.any(np.take_along_axis(z, witness[:, :, None], axis=-1) <
               np.take_along_axis(z, first[:, :, -1:], axis=-1))
            or exact["lower"] != 2 or exact["upper"] != 2):
        raise AssertionError("incorrect offline construction")
    expected = 1+sum(Fraction(1, j) for j in range(1, n+1))
    if int(loads.max()) != n+1 or Fraction(int(loads.sum()), len(orders)) != expected:
        raise AssertionError("incorrect nested-set simulation")
    return dict(n=n, width=2*n+1, orders=len(orders), optimum=2, maximum=n+1, mean=str(expected))


def audit(archive=ARCHIVE):
    reference = json.loads(REFERENCE.read_text())
    bound = json.loads(OPTIMUM.read_text())
    info = bound["widths"][str(W)]
    with np.load(archive, allow_pickle=False) as data:
        x, hot, first = (data[k] for k in ("keys", "hot", "first"))
        common, paid = int(data["common_blocks"]), int(data["common_loads"])
        digest = str(data["source"])
    if (x.ndim != 3 or x.dtype != np.float32 or hot.dtype != np.bool_ or first.dtype != np.uint8
            or x.shape[1] != W or not 0 < x.shape[2] <= 2*W*K or hot.shape != x.shape[::2]
            or first.shape != (len(x), W, K) or min(len(x), common, paid) < 1
            or common+len(x) != info["blocks"] or digest != bound["keys_and_masks_sha256"]
            or digest != reference["keys_and_masks_sha256"] or info["unresolved"]):
        raise ValueError("residual archive disagrees with reference")
    rows = []
    # Each mask is different. Group identical masks without changing any IDs.
    layouts, index = np.unique(hot, axis=0, return_inverse=True)
    for i, mask in enumerate(layouts):
        selected = index.reshape(-1) == i
        keys, ids = x[selected], first[selected]
        a, b = (rerank_blocks(keys, ids, mask, p) for p in ("minimum", "deferred"))
        if (not exposed(ids, a, mask).all() or np.any(
                np.take_along_axis(keys, b, -1).sum(2, dtype=np.float64) <
                np.take_along_axis(keys, ids, -1).sum(2, dtype=np.float64))):
            raise AssertionError("incorrect residual screen or infeasible floor")
        rows.extend(zip(costs(a, mask), costs(b, mask), (a != b).any((1, 2))))
    a, b, different = np.asarray(rows).T
    current, deferred = int(a.sum())+paid, int(b.sum())+paid
    if (current != info["causal"] or current != reference["widths"][str(W)]["minimum"]["cold_union"]
            or deferred < info["offline_upper"]):
        raise ValueError("reference counts or lower bound disagree")
    return dict(evidence="Fixed keys. Prefix proposals can be bought after a delay. CPU replay only.",
                keys_and_masks_sha256=digest, width=W, blocks=info["blocks"], screened=len(x),
                changed_lists=int(different.sum()), fewer=int((b < a).sum()), more=int((b > a).sum()),
                original=current, deferred=deferred, offline=info["offline_upper"],
                synthetic=[example(n) for n in range(1, 7)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keys", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.keys:
        extract(args.keys, args.archive, json.loads(REFERENCE.read_text()))
    text = json.dumps(audit(args.archive), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
