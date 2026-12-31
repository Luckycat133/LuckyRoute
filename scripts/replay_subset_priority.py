#!/usr/bin/env python3
"""CPU replay of causal tie-breaking at the minimum feasible new-load count."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text
from luckyroute.mixture_oracle import choices, eligibility, greedy_subset, minimum_union
from scripts.audit_mixture_oracle import anonymize, ARCHIVE, K, WIDTH
from scripts.replay_verification import masks_and_penalties, mass_threshold

FOLLOWUP = ROOT / "artifacts/mixture_followup.npz"
PRIORITY = ("rank", "frequency", "recent", "novel")
LOOKUP = [0] + [1 << i for i in range(K * WIDTH)]
ORDERS = ROOT / "artifacts/mixture_orders.npz"
CONFIRM = ROOT / "artifacts/mixture_confirmation.npz"
PERMUTATIONS = tuple(permutations(range(K)))
RADIX = K ** np.arange(K-1, -1, -1)
PERM_KEYS = np.asarray(PERMUTATIONS) @ RADIX
RANK_BITS = tuple(1 << (K-1-i) for i in range(K))


def pack_order(scores):
    """One of 720 permutations, low mass first and low key first on equal mass."""
    if not (scores.ndim == 2 and scores.shape[1] == K and np.isfinite(scores).all() and (scores >= 0).all()):
        raise ValueError("expected six finite nonnegative mixing scores per row")
    order = K-1 - np.argsort(scores[:, ::-1], axis=1, kind="stable")
    return np.searchsorted(PERM_KEYS, order @ RADIX).astype(np.uint16)


def sorted_choice(ranks, word, paid, order, seen=None):
    """Scan unpaid cold originals by gate mass, then try the frequency order."""
    candidates = [i for i in PERMUTATIONS[order] if ranks[i] and not ranks[i] & paid]
    dropped = 0
    for i in candidates:
        code = dropped | RANK_BITS[i]
        if not (word >> code) & 1:
            break
        dropped = code
    if seen is not None and dropped:
        count = bin(dropped).count("1")
        alternate = sorted(candidates, key=lambda j: seen[ranks[j]])[:count]
        code = sum(RANK_BITS[i] for i in alternate)
        if word >> code & 1:
            dropped = code
    return sum(m for m, bit in zip(ranks, RANK_BITS) if not bit & dropped), dropped


def encode(capture, expected_route_digest):
    z, g = [np.load(capture / f"{name}.npy", mmap_mode="r") for name in ("keys", "scores")]
    if (z.shape != (40, 8192, 384) or g.shape != z.shape or z.dtype != np.float32
            or g.dtype != np.float32):
        raise ValueError("incompatible gate tensors")
    route, values = hashlib.sha256(), hashlib.sha256()
    indices, ranked, orders = [], [], []
    for hot, key, score in zip(masks_and_penalties()[0], z, g):
        if not np.isfinite(key).all() or (score.sum(axis=1) == 0).any():
            raise ValueError("unexpected gated row")
        exact = np.argsort(-key, kind="stable")[:, :K]
        orders.append(pack_order(np.take_along_axis(score, exact, axis=1)))
        route.update(exact.astype("<u4").tobytes())
        values.update(score.tobytes())
        available = hot & (key > -9000)
        np.put_along_axis(available, exact, False, axis=1)
        if (available.sum(axis=1) < K).any():
            raise ValueError("insufficient spare residents")
        spare = np.argsort(np.where(available, -key, np.inf), kind="stable")[:, :K]
        ranked.append(eligibility(exact, score, hot, mass_threshold(),
                                  spare_scores=np.take_along_axis(score, spare, axis=1)))
        indices.append(anonymize(exact, hot))
    if route.hexdigest() != expected_route_digest:
        raise ValueError("different ordering of gates")
    return np.array(indices), np.array(ranked), values.hexdigest(), np.array(orders)


def encode_confirmation(capture, digest, destination):
    ids, ranked, scores, order = encode(capture, digest)
    with destination.open("xb") as f:
        np.savez_compressed(f, ids=ids, ranked=ranked, scores=scores, order=order,
                            tau=mass_threshold(), route=digest)


def decisions(ids, ranked, orders=None):
    """No temporal carry across blocks. Local names restart in every block."""
    paid = dict.fromkeys(PRIORITY, 0)
    if orders is not None:
        paid.update(sorted_mass=0, sorted_frequency=0)
    seen, last = Counter(), Counter()
    for t, (row, word) in enumerate(zip(ids, ranked), 1):
        ranks = [LOOKUP[i] for i in row]
        if len({m for m in ranks if m}) != sum(bool(m) for m in ranks):
            raise ValueError("duplicate nonresident ID")
        options = choices(ranks, word)
        freq = tuple(seen[m] for m in ranks)
        scores = (None, freq, tuple(last[m] for m in ranks), tuple(-x for x in freq))
        for name, rewards in zip(PRIORITY, scores):
            keep, omitted = greedy_subset(ranks, options, paid[name], priority=rewards)
            if not (word >> omitted) & 1:
                raise ValueError("inadmissible selection")
            paid[name] |= keep
        if orders is not None:
            for name, history in (("sorted_mass", None), ("sorted_frequency", seen)):
                keep, drop = sorted_choice(ranks, word, paid[name], orders[t-1], history)
                # Verify the conditional minimum, even when paid states differ.
                new = bin(keep & ~paid[name]).count("1")
                if not (word >> drop) & 1 or new != min(bin(m & ~paid[name]).count("1") for m, _ in options):
                    raise ValueError("sorted front failed minimum-count check")
                paid[name] |= keep
        yield paid.copy(), [mask for mask, _ in options]
        # Count all native choices, including those omitted by any comparator.
        for m in ranks:
            if m:
                seen[m] += 1
                last[m] = t


def replay(ids, ranked, orders=None):
    if (ids.shape != (40, 8192, K) or ids.dtype != np.uint8 or ids.max() > WIDTH*K
            or ranked.shape != ids.shape[:2] or ranked.dtype != np.uint64):
        raise ValueError("invalid archive")
    if orders is not None and (orders.shape != ranked.shape or orders.dtype != np.uint16
                               or orders.max() >= len(PERMUTATIONS)):
        raise ValueError("invalid gate order archive")
    permutation_rows = orders.reshape(-1, WIDTH).tolist() if orders is not None else None
    costs = []
    for j, (x, words) in enumerate(zip(ids.reshape(-1, WIDTH, K).tolist(), ranked.reshape(-1, WIDTH).tolist())):
        rows = list(decisions(x, words, None if permutation_rows is None else permutation_rows[j]))
        opt = minimum_union(sets for _, sets in rows)
        real = [bin(m).count("1") for m in rows[-1][0].values()]
        if min(real) < opt:
            raise AssertionError("inconsistent optimum")
        costs.append([opt, *real])
    matrix = np.array(costs, dtype=np.int64)
    spans = matrix.reshape(40, 16, 512//WIDTH, -1).sum(axis=(0, 2))
    out = {"blocks": len(costs), "offline_ranked": int(matrix[:, 0].sum())}
    for j, name in enumerate(rows[-1][0], 1):
        diff = matrix[:, j] - matrix[:, 1]
        out[name] = dict(cold_union=int(matrix[:, j].sum()),
                         improved_blocks=int((diff < 0).sum()), worse_blocks=int((diff > 0).sum()),
                         by_span=spans[:, j].tolist())
    return out


def regenerate(captures, archives, digests):
    """Bind compact gate orders to archived records without exporting the scores."""
    orders, followup = {}, {"tau": mass_threshold()}
    for name, path in zip(("development", "comparison", "validation"), captures):
        ids, ranked, sha, orders[name] = encode(path, digests[name])
        if name == "development":
            with np.load(ARCHIVE, allow_pickle=False) as a:
                if (str(a["scores_sha256"]) != sha or not np.array_equal(ids, a["ids"])
                        or not np.array_equal(ranked, a["ranked"])):
                    raise ValueError("different development gates")
        else:
            followup.update({name+"_ids": ids, name+"_ranked": ranked,
                             name+"_route": digests[name], name+"_scores": sha})
        orders[name+"_scores"] = sha
    archive, packed = archives
    if archive.exists():
        with np.load(archive, allow_pickle=False) as a:
            if any(not np.array_equal(a[key], val) for key, val in followup.items()):
                raise ValueError("existing anonymous gates differ")
    else:
        with archive.open("xb") as f:
            np.savez_compressed(f, **followup)
    with packed.open("xb") as f:
        np.savez_compressed(f, **orders)


def run(args):
    digests = json.loads((ROOT / "benchmarks/results/transfer_guard.json").read_text())["route_sha256"]
    if args.capture:
        regenerate(args.capture, (args.archive, args.orders), digests)
    oracle = json.loads((ROOT / "benchmarks/results/mixture_oracle.json").read_text())
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != oracle["archive_sha256"]:
        raise ValueError("different initial archive")
    paths = [ARCHIVE, args.archive, args.orders]
    with np.load(args.orders, allow_pickle=False) as orders:
        with np.load(ARCHIVE, allow_pickle=False) as a:
            if str(a["scores_sha256"]) != str(orders["development_scores"]):
                raise ValueError("different development scores")
            initial = replay(a["ids"], a["ranked"], orders["development"])
        if (initial["rank"]["cold_union"] != oracle["counts"]["subset"]
                or initial["offline_ranked"] != oracle["counts"]["ranked_optimum"]):
            raise ValueError("baseline mismatch")
        studies = dict(development=initial)
        with np.load(args.archive, allow_pickle=False) as a:
            if float(a["tau"]) != mass_threshold():
                raise ValueError("different threshold")
            for name in ("comparison", "validation"):
                if (str(a[name+"_route"]) != digests[name]
                        or str(a[name+"_scores"]) != str(orders[name+"_scores"])):
                    raise ValueError("unknown trace")
                studies[name] = replay(a[name+"_ids"], a[name+"_ranked"], orders[name])
    if not args.design_only:
        from scripts.replay_transfer_stress import CONFIRMATION, read_counts
        _, digest = read_counts(CONFIRMATION)
        with np.load(args.confirmation, allow_pickle=False) as a:
            if digest in digests.values() or digest != str(a["route"]) or float(a["tau"]) != mass_threshold():
                raise ValueError("different confirmation trace")
            studies["confirmation"] = replay(a["ids"], a["ranked"], a["order"])
        paths += [args.confirmation, CONFIRMATION]
    return dict(evidence="CPU replay of anonymous gate subsets. No timing or vocabulary measurements.",
                model="DeepSeek-V4.1", tau=mass_threshold(), width=WIDTH, k=K, studies=studies,
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=FOLLOWUP)
    ap.add_argument("--orders", type=Path, default=ORDERS)
    ap.add_argument("--confirmation", type=Path, default=CONFIRM)
    ap.add_argument("--design-only", action="store_true")
    ap.add_argument("--capture", nargs=3, type=Path, help="Private primary, matched and reference captures")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(run(args), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
