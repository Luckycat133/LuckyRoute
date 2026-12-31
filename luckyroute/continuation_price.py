"""Price a native cold expert by the estimated cost of buying it one row later.

Training may solve suffixes offline. Inference sees current keys and earlier
native occurrences within a block. A protected mode clips arbitrary predictions
to keep a deterministic key-loss guarantee. This is a fixed-input objective.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from . import mass_guard as mg, priced_oracle, priced_reuse as pr

HISTORY = 3
GAP_BINS = (.25, .5, 1.)
STRIDES = len(GAP_BINS)+1


def features(z, resident, k, scale, width, *, xp=np):
    """Return native IDs and integer feature codes for those IDs only."""
    pr._check(z, resident, k, width, scale, xp)
    if scale <= 0:
        raise ValueError("the feature scale must be positive")
    n, e = z.shape
    native = mg._top(xp, z, k)
    active = mg.membership(native, e, xp=xp)
    hits = active.astype(xp.int32).reshape(-1, width, e)
    previous = (xp.cumsum(hits, axis=1)-hits).reshape(n, e)
    count = xp.minimum(HISTORY-1, xp.take_along_axis(previous, native, -1)).astype(xp.int32)
    # A native cold ID always has at least one eligible resident substitute.
    backup = xp.max(xp.where(resident & ~active, z, -float("inf")), axis=1, keepdims=True)
    delta = xp.take_along_axis(z, native, -1)-backup
    level = sum((delta >= threshold*scale).astype(xp.int32) for threshold in GAP_BINS)
    rank = xp.arange(k)[None, :]
    slot = xp.arange(n)[:, None] % width
    code = ((slot*HISTORY+count)*k+rank)*STRIDES+level
    return native, code.astype(xp.int32)


def labels(z, resident, k, fee, width):
    """Exact counterfactual change in suffix cost with a single prepaid ID.

    Labels assume no other pending purchases. They are an approximation to
    the actual value of acquisition in a given state. Compute only at fit.
    """
    native, code = features(z, resident, k, fee, width)
    if width > 16:
        raise ValueError("suffix computation requires width <= 16")
    targets = np.zeros((*native.shape, 2), dtype=np.float64)
    charge = Fraction(float(fee))
    for start in range(0, len(z), width):
        end = start+width
        for t in range(start, end-1):
            again = np.isin(native[t], native[t+1:end]) & ~resident[native[t]]
            if not again.any():
                continue
            rest = z[t+1:end]
            base = priced_oracle.solve(rest, resident, k, fee).cost
            for rank in np.flatnonzero(again):
                e = int(native[t, rank])
                free = priced_oracle.solve(rest, resident, k, fee, prepaid=(e,)).cost
                if not 0 <= base-free <= charge:
                    raise ArithmeticError("invalid value of a prepaid expert")
                targets[t, rank] = (float((base-free)/charge), 1.)
    cold = ~resident[native]
    return code[cold], targets[cold]


def fit(pairs, k, width, shrink=16):
    """Pool the calibration examples, shrinking sparse bins to their parent."""
    if (type(k) is not int or k < 1 or type(width) is not int or width < 1
            or type(shrink) is not int or shrink < 1):
        raise ValueError("expected positive integer dimensions and smoothing count")
    code, target = (np.concatenate(v) for v in zip(*pairs))
    size = width*HISTORY*k*STRIDES
    if (code.ndim != 1 or not len(code) or code.dtype.kind not in "iu"
            or np.min(code) < 0 or np.max(code) >= size or target.shape != (len(code), 2)
            or not np.isfinite(target).all() or np.any((target < 0) | (target > 1))
            or np.any(target[:, 0] > target[:, 1])):
        raise ValueError("invalid calibration examples")
    ids = code.astype(np.intp)
    count = np.bincount(ids, minlength=size)
    totals = np.stack([np.bincount(ids, weights=col, minlength=size) for col in target.T], axis=-1)
    out = np.zeros_like(totals)
    result = {}
    for name, group in (("position", HISTORY*k*STRIDES), ("count", k*STRIDES),
                        ("rank", STRIDES), ("value", 1)):
        hits = count.reshape(-1, group).sum(1)[:, None]
        sums = totals.reshape(-1, group, 2).sum(1)
        if name == "position":
            estimate = sums/np.maximum(hits, 1)
        else:
            estimate = (sums + shrink*out[::group]) / (hits+shrink)
        out = np.repeat(estimate, group, axis=0)
        result[name] = np.clip(out[:, 0], 0., 1.)
    result["occurrence"] = np.clip(out[:, 1], 0., 1.)
    return result


def route(z, resident, k, price, width, table, *, scale=None, protect=False, xp=np):
    """Select by key minus predicted remaining price, preserving native eligibility.

    With protection, p lies between half and all of the remaining price.
    Omission charges debit that balance. A purchase permanently clears it.
    Without protection, only actual purchases affect later costs.
    """
    if (type(protect) is not bool or table.shape != (width*HISTORY*k*STRIDES,)
            or isinstance(price, (bool, np.bool_)) or not math.isfinite(price) or price <= 0):
        raise ValueError("expected a valid table, fee and protection flag")
    if xp is np and (not np.isfinite(table).all() or np.any((table < 0) | (table > 1))):
        raise ValueError("credits must lie in [0,1]")
    n, e = z.shape
    native, code = features(z, resident, k, price if scale is None else scale, width, xp=xp)
    active = mg.membership(native, e, xp=xp)
    # Each row has distinct native IDs. Scatter once instead of sorting
    # the entire population a second time just to recover those k ranks.
    hints = xp.zeros_like(z)
    values = table[code].astype(z.dtype)
    if xp is np:
        np.put_along_axis(hints, native, values, axis=-1)
    else:
        hints = xp.put_along_axis(hints, native, values, axis=-1)
    offer = (1.-hints)*float(price)
    remaining = xp.broadcast_to((~resident).astype(z.dtype)*float(price), (n//width, e))
    choices, charges = [], []
    for t in range(width):
        rows = slice(t, n, width)
        penalty = xp.minimum(remaining, offer[rows])
        if protect:
            penalty = xp.maximum(penalty, .5*remaining)
        adj = xp.where(active[rows] | resident, z[rows]-penalty, -float("inf"))
        selected = mg._top(xp, adj, k)
        chosen = mg.membership(selected, e, xp=xp)
        choices.append(selected)
        if protect:
            cutoff = xp.take_along_axis(adj, selected[:, -1:], -1)
            omitted = xp.where(active[rows], xp.minimum(penalty, xp.maximum(z[rows]-cutoff, 0.)), 0.)
            spend = xp.where(chosen, penalty, omitted)
            charges.append(xp.take_along_axis(spend, native[rows], -1))
            remaining = xp.maximum(0., remaining-spend)
        remaining = xp.where(chosen, 0., remaining)
    ids = xp.stack(choices, axis=1).reshape(n, k)
    ledger = xp.stack(charges, axis=1).reshape(n, k) if protect else None
    return pr.Decision(pr._ordered(z, ids, xp), native, ledger)

