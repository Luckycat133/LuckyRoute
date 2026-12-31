#!/usr/bin/env python3
"""Separate teacher-forced study of a roster updated from committed history.

Each layer observes unpenalized gates at its current inputs. Native votes
may therefore differ between interventions. Save only per-block demand sets
and unpenalized votes. A later CPU pass replays cache replacement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import verification_quality as quality
from luckyroute import prefix_history as history
from luckyroute._safety import atomic_write_text
from scripts import replay_history as replay

START, STRIDE, SPANS = 11264, 8192, 16
RESULTS = ROOT / "benchmarks/results"
REPORT = RESULTS / "history_quality.json"
DEV = RESULTS / "history_development.json"
ARCHIVE = ROOT / "artifacts/history_eval.npz"
MODES = ("exact", "fixed", "light", "moving", "matched", "fast")
LAYOUT = "initial"


def settings(calibration):
    profiles = replay.policies()
    if calibration["tau"] != replay.GRID[calibration["choice"]]:
        raise ValueError("unexpected calibration")
    keys = dict(moving="moving_0", matched="moving_" + str(calibration["choice"]))
    options = {k: profiles[keys.get(k, k)] for k in MODES}
    if len(set(options.values())) != len(options):
        raise ValueError("do not evaluate a duplicated policy")
    return options


def sources():
    return (Path(__file__), Path(history.__file__), Path(replay.__file__), replay.stress.COUNTS,
            replay.ARCHIVE, DEV, Path(replay.block_cache.__file__))


class Collector:
    """Observe a complete forward at a time in the isolated benchmark.

    The standard benchmark counts all non-native demand against a common
    initial roster. This selector supplies the moving roster at decision
    time and preserves its votes for a separate replacement replay.
    """

    def __init__(self, configs, prior, initial, native):
        if any(np.unique(rows, axis=0).shape[0] != replay.LAYERS for rows in (initial, native)):
            raise ValueError("cannot uniquely identify routed layers")
        self.configs = {m: replay.schedules(*c) for m, c in configs.items()}
        self.prior, self.initial, self.native = prior, initial, native
        self.saved = {m: [] for m in MODES}
        self.mask_hashes = {m: [] for m in MODES}
        self.pending = []
        self.complete = 0

    def flush(self):
        if not self.pending:
            return
        if len(self.pending) != replay.LAYERS:
            raise RuntimeError("incomplete layer capture")
        mx = self.mx
        votes, demand, masks, checks = (mx.stack(col) for col in zip(*self.pending))
        mx.eval(votes, demand, masks, checks)
        if not np.array(checks).all():
            raise RuntimeError("unexpected gate order or starting roster")
        self.saved[self.mode].append(np.stack([np.array(votes), np.array(demand)]).transpose(0, 2, 1, 3))
        ordered = np.array(masks).transpose(1, 0, 2)
        self.mask_hashes[self.mode].append(quality.digest(ordered.tobytes()))
        self.pending.clear()
        self.complete += 1

    def __call__(self, xp, mode, z, g, hot, pen, scale, threshold):
        if len(self.pending) == replay.LAYERS:
            self.flush()
        if not self.pending:
            self.mode = mode
            self.mx = xp
        if (mode != self.mode or mode != MODES[self.complete % len(MODES)]
                or z.shape != (replay.LENGTH, replay.EXPERTS)):
            raise RuntimeError("wrong mode or row count")
        layer = len(self.pending)
        expected = self.native if mode == "exact" else self.initial
        correct = xp.all(hot == xp.array(expected[layer]))
        if mode == "exact":
            ids = quality.route(xp, mode, z, g, hot, pen, scale, threshold)
            masks = xp.broadcast_to(hot, (replay.BLOCKS, replay.EXPERTS))
            votes = None
        else:
            config = self.configs[mode][layer]
            ids, masks, votes = history.select_epochs(z, g, xp.array(self.prior[layer]), config, xp=xp)
            correct = correct & xp.all(masks[0] == hot) & xp.all(xp.sum(masks, axis=1) == config.capacity)
        selected = replay.mg.membership(ids, replay.EXPERTS, xp=xp)
        need = xp.any(selected.reshape(-1, replay.WIDTH, replay.EXPERTS), axis=1)
        self.pending.append((need if votes is None else votes, need, masks, correct))
        return ids

    def finish(self, archive):
        self.flush()
        if self.complete != SPANS * len(MODES) or any(len(x) != SPANS for x in self.saved.values()):
            raise RuntimeError("incomplete policy coverage")
        with archive.open("xb") as f:
            np.savez_compressed(f, modes=np.asarray(MODES), mask_sha256=list(self.mask_hashes.values()), **{
                name: replay.pack([np.stack(rows)[:, i] for rows in self.saved.values()])
                for i, name in enumerate(("votes", "demand"))})


def run(args):
    development = json.loads(DEV.read_text())
    setup = settings(development["calibration"])
    fit = replay.prior()
    initial = replay.rank_mask(fit, replay.stress.LAYOUT)
    native = quality.masks_and_penalties()[0]
    collector = Collector(setup, fit, initial, native)
    if args.live:
        if args.archive.exists():
            raise FileExistsError("choose a fresh archive")
        if json.loads(json.dumps(replay.evaluate())) != development:
            raise ValueError("stale development replay")
    args.n_spans, args.offset, args.length, args.stride = SPANS, START, replay.LENGTH, STRIDE
    args.capture = None
    plan = {"settings": setup, "window": replay.WINDOW,
            "calibration": development["calibration"], "initial_mask": quality.digest(initial.tobytes())}
    quality.run(args, modes=MODES, selector=collector, extra_files=sources(), match_plan=plan,
                layouts={LAYOUT: (initial, np.zeros_like(initial, dtype=np.float32))},
                layout_for={k: LAYOUT for k in MODES[1:]}, limits={k: v[1] for k, v in setup.items()})
    if args.live:
        collector.finish(args.archive)
        report = json.loads(args.out.read_text())
        report["files"][args.archive.name] = quality.digest(args.archive.read_bytes())
        report["evidence"] = ("GPU teacher forcing with simulated history. Cold counts use the original "
                              "baseline mask for exact and the common initial mask otherwise. "
                              "Replacement and moving-mask costs come from separate CPU replay.")
        atomic_write_text(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path(quality.DEFAULT_MODEL_DIR) / quality.DEFAULT_MODEL_SPECS[0].name)
    parser.add_argument("--arrow", type=Path)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args())
