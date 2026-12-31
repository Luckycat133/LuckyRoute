"""Partition-independent reference for one sequence and one routed layer.

An epoch covers a fixed number of *committed* positions. Freeze the logical
roster throughout an epoch. Each complete epoch contributes one vote for
each distinct unpenalized expert at the inputs actually seen. A rejected
suffix never changes the next roster. No device readiness is consulted.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import mass_guard as mg


@dataclass(frozen=True)
class Schedule:
    capacity: int
    k: int
    tau: float
    width: int = 8
    window: int = 16
    gain: int = 16

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.capacity, self.k, self.width, self.window, self.gain))
                or not 1 <= self.k <= self.capacity or not 1 <= self.width <= 16
                or self.window <= 0 or self.gain < 0
                or type(self.tau) not in (int, float) or not math.isfinite(self.tau) or not 0 <= self.tau < 1):
            raise ValueError("invalid capacity, top-k, width, window, gain or mixture limit")


def _prior(counts, cfg):
    x = np.asarray(counts)
    if (x.ndim != 1 or len(x) < cfg.capacity or x.dtype.kind not in "iu" or (x < 0).any()
            or (int(x.max()) + cfg.window * cfg.gain + 1) * len(x) > np.iinfo(np.int32).max):
        raise ValueError("expected integer prior counts fitting the ranking key")
    return x.astype(np.int32, copy=True)


def _check_rows(z, g, e):
    if (z.ndim != 2 or z.shape != g.shape or z.shape[1] != e or len(z) == 0
            or z.dtype.kind != "f" or g.dtype.kind != "f" or (g < 0).any()
            or not np.isfinite(g).all() or not np.isfinite(z).all()):
        raise ValueError("expected finite [positions, experts] keys and nonnegative mixing scores")


def rosters(touches, prior, cfg, *, history=None, xp=np):
    """Exclusive sliding window over complete native-demand sets, in integers.

    Return a permutation per epoch, with the first capacity entries resident.
    Device callers validate the prior and schedule before dispatch.
    """
    n, experts = touches.shape
    if xp is np:
        prior = _prior(prior, cfg)
        if (touches.dtype != np.bool_ or prior.shape != (experts,) or not n
                or (history is not None and (history.ndim != 2 or history.shape[1] != experts
                                             or len(history) > cfg.window or history.dtype != np.bool_))):
            raise ValueError("expected boolean block sets matching the prior")
    all_rows = touches if history is None else xp.concatenate([history, touches], axis=0)
    csum = xp.concatenate([xp.zeros((1, experts), dtype=xp.int32),
                           xp.cumsum(all_rows.astype(xp.int32), axis=0)], axis=0)
    ends = xp.arange(n) + (len(all_rows) - n)
    recent = csum[ends] - csum[xp.maximum(ends - cfg.window, 0)]
    # Break count ties by smaller expert ID on either backend.
    priority = prior + recent.astype(xp.int32) * cfg.gain
    return xp.argsort(xp.arange(experts) - priority * experts, axis=1)


def select_epochs(keys, scores, prior, cfg, *, history=None, xp=np):
    """Route one or more whole epochs with no sequential per-token loop.

    Reindex each epoch so its moving roster occupies the same column prefix.
    Strict ranks preserve original selection order under that permutation.
    Mixing scores are never rank transformed. Return chosen IDs, per-epoch
    eligibility masks, and the native-demand sets used by the next epoch.
    """
    n, e = keys.shape
    if xp is np:
        _check_rows(keys, scores, e)
    if n % cfg.width:
        raise ValueError("need complete epochs")
    order = mg._top(xp, keys, e)
    native = order[:, :cfg.k]
    touches = xp.any(mg.membership(native, e, xp=xp).reshape(-1, cfg.width, e), axis=1)
    perm = rosters(touches, prior, cfg, history=history, xp=xp)
    hot = xp.argsort(perm, axis=1) < cfg.capacity
    ranks = e - xp.argsort(order, axis=1).astype(xp.float32)

    def reindex(values):
        by_epoch = values.reshape(-1, cfg.width, e)
        return xp.take_along_axis(by_epoch, perm[:, None, :], axis=-1).reshape(n, e)

    z = reindex(ranks)
    curve = mg.frontier(z, reindex(scores), xp.arange(e) < cfg.capacity, cfg.k, xp=xp)
    local = mg.select(z, curve, cfg.tau, cfg.width, xp=xp)
    original = xp.take_along_axis(perm[:, None, :], local.reshape(-1, cfg.width, cfg.k), axis=-1)
    return original.reshape(n, cfg.k), hot, touches


@dataclass(frozen=True, eq=False)
class Preview:
    start: int
    ids: np.ndarray
    resident: np.ndarray


class PrefixHistory:
    """Single-owner CPU reference. A new preview invalidates the previous one.

    Commit only input rows that actually become part of this sequence.
    Reevaluate a corrected token with its own gate inputs. A continuation
    can cross epoch boundaries. At most width - 1 raw rows persist after
    commit. The caller gives each layer the same accepted length.
    """

    def __init__(self, prior, cfg: Schedule):
        self._cfg = cfg
        self._prior = _prior(prior, cfg)
        self._history = np.zeros((0, len(self._prior)), dtype=bool)
        self._partial = self._pending = None
        self._position = 0

    @property
    def position(self):
        return self._position

    def preview(self, keys, scores) -> Preview:
        cfg = self._cfg
        z, g = np.asarray(keys), np.asarray(scores)
        _check_rows(z, g, len(self._prior))
        length = len(z)
        if self._partial is not None:
            if any(a.dtype != b.dtype for a, b in zip(self._partial, (z, g))):
                raise ValueError("keep gate precision fixed within an epoch")
            z, g = (np.concatenate([a, b]) for a, b in zip(self._partial, (z, g)))
        start = len(z) - length
        pad = (-len(z)) % cfg.width
        zp, gp = (np.pad(x, ((0, pad), (0, 0))) for x in (z, g))
        ids, masks, touches = select_epochs(zp, gp, self._prior, cfg, history=self._history)
        result = Preview(self._position, ids[start:len(z)].copy(),
                         masks[np.arange(start, len(z)) // cfg.width])
        result.ids.flags.writeable = result.resident.flags.writeable = False
        # Private copies prevent mutations of inputs or returned views from
        # changing the state committed with this preview.
        self._pending = result, length, zp, gp, touches
        return result

    def commit(self, preview: Preview, accepted: int) -> None:
        if self._pending is None or self._pending[0] is not preview:
            raise RuntimeError("stale, already resolved or foreign preview")
        _, length, z, g, touches = self._pending
        if type(accepted) is not int or not 0 <= accepted <= length:
            raise ValueError("invalid number of accepted input positions")
        width = self._cfg.width
        end = self._position % width + accepted
        complete, remaining = divmod(end, width)
        if complete:
            updated = np.concatenate([self._history, touches[:complete]])
            self._history = updated[-self._cfg.window:].copy()
        self._partial = ((z[end-remaining:end].copy(), g[end-remaining:end].copy())
                         if remaining else None)
        self._position += accepted
        self._pending = None
