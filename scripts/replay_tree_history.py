"""Check accepted routes against archived shortlists under synthetic tree proposals."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute._safety import atomic_write_text
from scripts import replay_committed as base


def evaluate() -> dict:
    prior, cfg, roster, inputs, targets = base.read(base.ARCHIVE)
    seq = base.streaming.CommittedSequence(prior, cfg)
    rng = np.random.default_rng(411)
    parents = [-1] + [(i - 1) // 2 for i in range(1, 16)]
    width = cfg[0].width
    attempt = calls = cancelled = discarded = checked = crossings = peak_staged = 0
    while seq.position < base.LENGTH:
        start = seq.position
        cancel = (attempt % 7) == 0
        path = []
        if not cancel:
            node = (attempt * 7 + 3) % 16
            cur = node
            while cur != -1:
                path.append(cur)
                cur = parents[cur]
            path.reverse()
            path = path[:base.LENGTH - start]
        with seq.begin_tree(parents) as step:
            for layer, ((z, g), y) in enumerate(zip(inputs, targets)):
                keys = rng.standard_normal((16, z.shape[1])).astype(z.dtype)
                rates = rng.random((16, g.shape[1])).astype(g.dtype)
                if path:
                    sl = slice(start, start + len(path))
                    keys[path] = z[sl]
                    rates[path] = g[sl]
                route = step.route(layer, keys, rates)
                calls += 1
                if path:
                    idx = np.arange(start, start + len(path))
                    exp_res = roster[idx // width, layer]
                    if not (np.array_equal(route.ids[path], y[sl]) and np.array_equal(route.resident[path], exp_res)):
                        raise ValueError(f"mismatch at attempt={attempt} layer={layer}")
            peak_staged = max(peak_staged, int(step.staged_bytes))
            if not cancel and path:
                step.commit_to(path[-1])
                checked += len(path) * len(targets)
                if (start // width) != ((start + len(path) - 1) // width):
                    crossings += 1
            else:
                step.abort()
                cancelled += 1
        discarded += len(parents) - len(path)
        if seq.position != start + len(path):
            raise ValueError("unexpected committed position")
        attempt += 1
    return {
        "label": "CPU fixed gate shortlists and synthetic branches",
        "calls": attempt, "layer_calls": calls, "cancelled": cancelled,
        "discarded_rows": discarded, "checked_accepted_layer_positions": checked,
        "noncancelled_paths_crossing_epoch_boundary": crossings,
        "peak_staged_bytes": peak_staged,
        "ordered_id_sha256": base._digest(targets),
        "archive_sha256": base.digest(base.ARCHIVE.read_bytes()),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    raw = json.dumps(evaluate(), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")
