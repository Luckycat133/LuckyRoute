"""Bounded CPU state for one committed sequence across multiple MoE layers.

The caller owns one router per sequence and submits layers in forward order.
A step may cross one or more logical epoch boundaries. No state is published
until the *same* accepted length is known for every layer. This object does
not own model KV state or perform weight loads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import mass_guard as mg
from .prefix_history import Schedule, _check_rows, _prior
from ._tree_path import path_depths


@dataclass(frozen=True)
class _Layer:
    votes: tuple[np.ndarray, ...]  # Packed union of native IDs per completed epoch.
    counts: np.ndarray
    resident: np.ndarray
    native: np.ndarray
    paid: np.ndarray


class Routes(NamedTuple):
    ids: np.ndarray
    resident: np.ndarray


def _start(prior, cfg, votes, counts):
    priority = prior + counts * cfg.gain
    mask = np.zeros(len(prior), dtype=bool)
    mask[np.argsort(-priority, kind="stable")[:cfg.capacity]] = True
    empty = np.zeros_like(mask)
    return _Layer(votes, counts, mask, empty, empty)


def _absorb(state, cfg, prior, native_ids, ids, complete):
    native = state.native.copy()
    native[native_ids] = True
    if not complete:
        paid = state.paid.copy()
        paid[ids] = True
        paid &= ~state.resident
        return _Layer(state.votes, state.counts, state.resident, native, paid)
    counts = state.counts + native
    votes = state.votes
    if len(votes) == cfg.window:
        counts -= np.unpackbits(votes[0], count=len(prior))
        votes = votes[1:]
    return _start(prior, cfg, votes + (np.packbits(native),), counts)


def _segments(position, length, width):
    start = 0
    while start < length:
        end = min(length, start + width - (position + start) % width)
        yield slice(start, end), (position + end) % width == 0
        start = end


def _preview(state, cfg, prior, position, keys, scores):
    native, chosen, masks = [], [], []
    for sl, complete in _segments(position, len(keys), cfg.width):
        z, g = keys[sl], scores[sl]
        curve = mg.frontier(z, g, state.resident, cfg.k)
        ids = mg.select(z, curve, cfg.tau, len(z))
        # Top-k of the union can be formed from the old top-k and the added
        # candidates alone. Previously selected cold IDs suffice to reconstruct
        # earlier payment since recovery never drops an original first use.
        if state.paid.any():
            covered = mg.membership(ids, len(prior))
            covered |= state.paid & mg.membership(curve.exact, len(prior))
            ids = mg._top(np, np.where(covered, z, -np.inf), cfg.k)
        masks.append(np.broadcast_to(state.resident, z.shape))
        native.append(curve.exact)
        chosen.append(ids)
        if sl.stop < len(keys):
            state = _absorb(state, cfg, prior, curve.exact, ids, complete)
    return np.concatenate(native), np.concatenate(chosen), np.concatenate(masks)


def _preview_tree(state, cfg, prior, position, keys, scores, parents, depths):
    """Batch rows sharing one epoch start. Only ancestors contribute to each visible set."""
    n, experts = keys.shape
    k = cfg.k
    native = np.empty((n, k), dtype=np.intp)
    chosen = np.empty((n, k), dtype=np.intp)
    masks = np.empty((n, experts), dtype=bool)
    visible = np.empty((n, experts), dtype=bool)

    origins = [-1] * n
    groups = {}
    for i in range(n):
        if i == 0:
            orig = -1
        else:
            p = parents[i]
            orig = p if (position + depths[i]) % cfg.width == 0 else origins[p]
        origins[i] = orig
        groups.setdefault(orig, []).append(i)

    states = {-1: state}
    child_origins = set(groups) - {-1}

    for orig, rows in groups.items():
        group_state = states[orig]
        row_arr = np.asarray(rows, dtype=np.intp)
        curve = mg.frontier(keys[row_arr], scores[row_arr], group_state.resident, k)
        local = mg.select(keys[row_arr], curve, cfg.tau, 1)
        first = mg.membership(local, experts)
        exact_mask = mg.membership(curve.exact, experts)

        native[row_arr] = curve.exact
        masks[row_arr] = group_state.resident

        for idx_pos, i in enumerate(rows):
            p = parents[i]
            parent_vis = group_state.paid if p == orig else visible[p]
            visible[i] = first[idx_pos] | parent_vis

        eligible = first | (visible[row_arr] & exact_mask)
        chosen[row_arr] = mg._top(np, np.where(eligible, keys[row_arr], -np.inf), k)

        for i in rows:
            if i in child_origins:
                path = []
                cur = i
                while cur != orig:
                    path.append(cur)
                    cur = parents[cur]
                path.reverse()
                path_arr = np.asarray(path, dtype=np.intp)
                states[i] = _absorb(group_state, cfg, prior, native[path_arr], chosen[path_arr], True)

    return native, chosen, masks


def _commit(state, cfg, prior, position, native, chosen, accepted):
    for sl, complete in _segments(position, accepted, cfg.width):
        state = _absorb(state, cfg, prior, native[sl], chosen[sl], complete)
    return state


class CommittedSequence:
    """Single-owner sequence. Configuration and prior are pinned for its entire life."""

    def __init__(self, counts, schedules):
        configs = tuple(schedules)
        table = np.asarray(counts)
        if (not configs or any(type(c) is not Schedule for c in configs)
                or table.ndim != 2 or len(table) != len(configs)
                or len({cfg.width for cfg in configs}) != 1):
            raise ValueError("one schedule per layer and a common epoch width required")
        self._config = configs
        self._prior = tuple(_prior(row, cfg) for row, cfg in zip(table, configs))
        self._layers = tuple(_start(p, c, (), np.zeros_like(p))
                             for p, c in zip(self._prior, configs))
        self._position = 0
        self._active = None

    @property
    def position(self):
        return self._position

    @property
    def state_bytes(self):
        """Committed NumPy payload only. Excludes temporaries and object overhead."""
        total = 0
        for prior, state in zip(self._prior, self._layers):
            arrays = [prior, state.counts, state.resident, state.paid, state.native, *state.votes]
            total += sum({id(a): a.nbytes for a in arrays}.values())
        return total

    def begin(self, length):
        """Begin a speculative call of 1 to 16 input rows per layer."""
        if self._active is not None:
            raise RuntimeError("resolve or abort the active call first")
        if type(length) is not int or not 1 <= length <= 16:
            raise ValueError("expected 1 to 16 rows")
        self._active = _Step(self, length)
        return self._active

    def begin_tree(self, parent_indices):
        """Preview a tree of 1 to 16 nodes. Use commit_to(node) or abort()."""
        if self._active is not None:
            raise RuntimeError("Cannot begin a new step while another step is active")
        if isinstance(parent_indices, (bool, np.bool_)) or np.ndim(parent_indices) == 0:
            raise ValueError("parent_indices must be a 1D sequence or array, not scalar/0d")
        if not isinstance(parent_indices, (list, tuple, np.ndarray)):
            raise ValueError("parent_indices must be a list, tuple, or numpy ndarray")
        n = len(parent_indices)
        depths = tuple(int(d) for d in path_depths(parent_indices, n))
        parents = tuple(int(p) for p in parent_indices)
        step = _Step(self, n, parents, depths)
        self._active = step
        return step


class _Step:
    def __init__(self, owner, n, parents=None, depths=None):
        self._owner, self._length = owner, n
        self._parents, self._depths = parents, depths
        self._rows = []

    def __enter__(self):
        self._validate()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._owner._active is self:
            self.abort()

    def _validate(self):
        if self._owner._active is not self:
            raise RuntimeError("stale or resolved call")
        return self._owner

    @property
    def staged_bytes(self):
        return sum(a.nbytes for pair in self._rows for a in pair)

    def route(self, layer, keys, scores):
        """Return detached output. A failed layer leaves the entire call uncommitted."""
        owner = self._validate()
        if (type(layer) is not int or layer != len(self._rows) or layer >= len(owner._layers)):
            raise ValueError("submit each layer once in forward order")
        prior = owner._prior[layer]
        z, g = np.asarray(keys), np.asarray(scores)
        _check_rows(z, g, len(prior))
        if len(z) != self._length or z.dtype not in (np.float32, np.float64) or g.dtype != z.dtype:
            raise ValueError("expected the announced number of matching floating rows")
        native, ids, masks = self._preview_rows(owner, layer, prior, z, g)
        storage = np.uint16 if len(prior) <= 65536 else np.int32
        self._rows.append((native.astype(storage), ids.astype(storage)))
        return Routes(ids, masks)

    def _preview_rows(self, owner, layer, prior, z, g):
        args = (owner._layers[layer], owner._config[layer], prior, owner.position, z, g)
        if self._parents is None:
            return _preview(*args)
        return _preview_tree(*args, self._parents, self._depths)

    def commit_to(self, node):
        """Publish the root-to-node path on every layer. Use abort() for no rows."""
        owner = self._validate()
        if self._parents is None:
            raise RuntimeError("commit_to requires an active tree step with parent indices")
        if isinstance(node, (bool, np.bool_)) or not isinstance(node, (int, np.integer)):
            raise ValueError("node must be an integer index, not bool")
        idx = int(node)
        n = len(self._parents)
        if idx < 0 or idx >= n:
            raise ValueError(f"node index {idx} out of range for tree of size {n}")
        path = []
        cur = idx
        while cur != -1:
            path.append(cur)
            cur = self._parents[cur]
        path.reverse()
        self._publish(owner, [(a[path], b[path]) for a, b in self._rows], len(path))

    def commit(self, accepted):
        owner = self._validate()
        if type(accepted) is not int or not (0 <= accepted <= self._length):
            raise ValueError("accepted must be an int in [0, self._length]")
        if self._parents is not None and accepted != 0:
            raise RuntimeError("use commit_to for a tree")
        self._publish(owner, self._rows, accepted)

    def _publish(self, owner, rows, accepted):
        if accepted:
            if len(rows) != len(owner._layers):
                raise RuntimeError("all layers must finish before accepting input")
            # Build a replacement tuple first. Exceptions leave the previous
            # snapshot intact, including all partial epochs and running counts.
            updated = tuple(_commit(layer, cfg, prior, owner.position, native, ids, accepted)
                            for layer, cfg, prior, (native, ids) in zip(
                                owner._layers, owner._config, owner._prior, rows))
            owner._layers = updated
            owner._position += accepted
        self._rows.clear()
        owner._active = None

    def abort(self):
        """Cancel a complete or partial speculative call without adding any votes."""
        self.commit(0)
