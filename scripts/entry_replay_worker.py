#!/usr/bin/env python3
"""Private diagnostic worker and replay adapter for post-prefill entry history."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute.entry_runtime import EntryAdapter
from scripts import bench_entry as bench_entry_mod, fixed_worker

LAYERS = bench_entry_mod.LAYERS
EXPERTS = bench_entry_mod.EXPERTS
BANNER = bench_entry_mod.BANNER
ARMS = ("capture", "short", "replay", "replay_short")
REPLAY_MODES = ("replay", "replay_short")
FRAME_BYTES = LAYERS * EXPERTS


def read_frames(raw: bytes | bytearray | memoryview, expected_requests: int | None = None) -> np.ndarray:
    buf = bytes(raw)
    if not buf or len(buf) % FRAME_BYTES != 0:
        raise ValueError(f"invalid frame buffer length {len(buf)}")
    count = len(buf) // FRAME_BYTES
    if expected_requests is not None and count != expected_requests:
        raise ValueError(f"expected {expected_requests} requests in frames, got {count}")
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(count, LAYERS, EXPERTS)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("frame buffer contains non-binary flags")
    return np.array(arr, copy=True, order="C")


class ReplayAdapter(EntryAdapter):
    """EntryAdapter subclass supporting replay scoring masks without altering physical slots."""

    def __init__(self, runtime, batch_generator, mx, *, mode, frames=None, observe=None):
        if mode not in ARMS:
            raise ValueError(f"unsupported diagnostic mode {mode!r}")
        if observe is not None and not callable(observe):
            raise TypeError("observe must be callable or None")
        self._diag_mode = mode
        self._frames = None
        if mode in REPLAY_MODES:
            if frames is None:
                raise ValueError(f"frames required for mode {mode!r}")
            arr = np.asarray(frames)
            if arr.dtype != np.uint8:
                raise ValueError(f"replay frames must have dtype uint8, got {arr.dtype}")
            if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1:] != (LAYERS, EXPERTS):
                raise ValueError(f"invalid replay frames shape {arr.shape}")
            if not np.all((arr == 0) | (arr == 1)):
                raise ValueError("replay frames must contain only 0 or 1")
            frames_copy = np.array(arr, dtype=np.uint8, order="C", copy=True)
            frames_copy.flags.writeable = False
            self._frames = frames_copy
        elif frames is not None:
            raise ValueError(f"frames must be None for mode {mode!r}")

        self._mx = mx
        self._req_idx = -1
        self._active_replay_rows = None
        self._pending_used_layers = None
        self._last_applied_digest = None
        self._caller_observe = observe
        self._capture_stream = None

        short = mode in ("short", "replay_short")

        def _wrapped_observe(step, width, kept):
            if step == 0:
                self._commit_request_used_layers()
            if self._caller_observe is not None:
                self._caller_observe(step, width, kept)

        super().__init__(runtime, batch_generator, mx, mode="entry", short=short, observe=_wrapped_observe)

    @property
    def diag_mode(self) -> str:
        return self._diag_mode

    @property
    def last_applied_digest(self) -> str | None:
        return self._last_applied_digest

    def set_capture_stream(self, stream) -> None:
        self._capture_stream = stream

    def _build_replay_rows(self, req_idx: int):
        if self._frames is None:
            raise RuntimeError("replay frames not configured")
        if req_idx < 0 or req_idx >= self._frames.shape[0]:
            raise IndexError(f"replay frame index {req_idx} out of range for {self._frames.shape[0]} requests")
        frame = self._frames[req_idx]
        mx = self._mx
        return tuple(
            mx.array(row.astype(np.int32) - 1, dtype=mx.int32)
            for row in frame
        )

    def _entry_score_mask(self, lid, mask):
        applied = super()._entry_score_mask(lid, mask)
        if lid == 0 and self._staged is not None:
            self._req_idx += 1
            self._pending_used_layers = [None] * LAYERS
            self._active_replay_rows = (
                self._build_replay_rows(self._req_idx) if self._diag_mode in REPLAY_MODES else None
            )
        if self._diag_mode in REPLAY_MODES:
            if self._active_replay_rows is None:
                raise RuntimeError("missing active replay rows for replay mode")
            if not (0 <= lid < len(self._active_replay_rows)):
                raise IndexError(f"replay layer index {lid} out of range")
            applied = self._active_replay_rows[lid]
        if self._pending_used_layers is not None:
            self._pending_used_layers[lid] = applied
        return applied

    def _commit_request_used_layers(self):
        if self._pending_used_layers is None:
            return
        layers_to_eval = [x for x in self._pending_used_layers if x is not None]
        if len(layers_to_eval) != LAYERS:
            raise RuntimeError("incomplete applied scoring masks at request commit")
        self._mx.eval(*layers_to_eval)
        frame = np.zeros((LAYERS, EXPERTS), dtype=np.uint8)
        for lid, arr in enumerate(layers_to_eval):
            vals = np.asarray(arr)
            if vals.shape != (EXPERTS,):
                raise ValueError(f"unexpected applied mask shape at layer {lid}: {vals.shape}")
            frame[lid] = (vals == 0).astype(np.uint8, copy=False)
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self._last_applied_digest = hashlib.sha256(frame.tobytes()).hexdigest()
        if self._capture_stream is not None and self._diag_mode == "capture":
            raw = frame.tobytes()
            if self._capture_stream.write(raw) != len(raw):
                raise OSError("incomplete capture frame write")
        self._pending_used_layers = None

    def close(self):
        res = super().close()
        self._active_replay_rows = None
        self._pending_used_layers = None
        return res


def attach(folder, mode, *args, **kwargs):
    """Attach ReplayAdapter for diagnostic capture/short/replay/replay_short runs."""
    if mode not in ARMS:
        raise ValueError(f"unsupported diagnostic mode {mode!r}")
    import mlx.core as mx
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from luckyroute.omlx_plugin import load_profile_runtime

    folder_path = Path(folder)
    payload_path = folder_path / "profiles.json"
    static_mask = bench_entry_mod._static_residents_from_payload(payload_path.read_bytes())

    frames = None
    if mode in REPLAY_MODES:
        input_path = folder_path / "input.bin"
        if not input_path.exists():
            raise FileNotFoundError(f"missing replay input buffer at {input_path}")
        frames = read_frames(input_path.read_bytes())

    rt = load_profile_runtime(*args, **kwargs)
    if not rt.uniform or rt.limits != (bench_entry_mod.hooks.trial.UNIFORM_DELTA,) * LAYERS:
        raise RuntimeError("expected the fixed reference mask")

    calls_stream = (folder_path / "calls.bin").open("xb", buffering=0)
    entry_stream = (folder_path / "entry_records.jsonl").open("xb", buffering=0)
    capture_stream = (folder_path / "output.bin").open("xb", buffering=0) if mode == "capture" else None

    def record_geometry(step, width, kept):
        raw = (b"\0" if step == 0 else b"") + bytes([16 * width + kept])
        if calls_stream.write(raw) != len(raw):
            raise OSError("incomplete verifier record")
        if step == 0:
            masks = adapter.entry_masks
            mx.eval(*masks)
            summary = bench_entry_mod._summarize_entry_masks(masks, static_mask)
            used_digest = adapter.last_applied_digest
            if used_digest is None:
                raise RuntimeError("missing applied scoring digest at step 0")
            record = {
                "sha256": summary["sha256"],
                "occupied": summary["occupied"],
                "overlap": summary["overlap"],
                "used_sha256": used_digest,
            }
            line = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
            if entry_stream.write(line) != len(line):
                raise OSError("incomplete entry record")

    adapter = ReplayAdapter(rt, bg, mx, mode=mode, frames=frames, observe=record_geometry)
    if capture_stream is not None:
        adapter.set_capture_stream(capture_stream)
    fixed_worker.start(adapter, folder)
    print(BANNER + mode, flush=True)
    return rt
