#!/usr/bin/env python3
"""Search for primal and dual proofs with SciPy HiGHS (SciPy >= 1.10).

Only the producer uses an optimizer. LP solutions can be fractional or
imprecise. We emit a certificate only when the independent verifier accepts
it. No claim that this search will succeed on arbitrary traces.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute.savings_bound import Cut, CutModel
from scripts import audit_savings

MAX_ITERS = 160
SCALE = 1 << 20


def _lp(profit: np.ndarray, ax: list[np.ndarray], rhs: list[int], cols: np.ndarray, integer: bool):
    A = np.array([a[cols] for a in ax], dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    res = linprog(
        -profit[cols],
        A_ub=A,
        b_ub=b,
        bounds=(0.0, 1.0),
        method="highs" if integer else "highs-ds",
        integrality=1 if integer else 0,
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return res


def _build_terms(cuts: list[Cut], lam: np.ndarray) -> tuple[int, list[list]]:
    weights = [max(0, round(float(w)*SCALE)) for w in lam]
    divisor = math.gcd(SCALE, *weights)
    terms = [[w//divisor, c.r, c.u, list(c.anchors)] for c, w in zip(cuts, weights) if w]
    return SCALE//divisor, terms


def propose(model: CutModel, limit: int) -> dict:
    n_jobs = len(model.jobs)
    if n_jobs == 0:
        return dict(selected=[], scale=1, terms=[])
    n_vars = len(model.profit)
    cols = np.arange(n_jobs, dtype=np.int64)
    cuts: list[Cut] = []
    lookup: set[Cut] = set()
    ax: list[np.ndarray] = []
    rhs: list[int] = []

    def append(cut: Cut) -> None:
        if cut in lookup:
            return
        coeff, bound = model.row(cut, limit)
        ax.append(coeff.astype(np.int8))
        rhs.append(int(bound))
        cuts.append(cut)
        lookup.add(cut)

    for r in sorted({int(j.start) for j in model.jobs}):
        anchors = tuple(
            int(ts[idx]) if (idx := int(np.searchsorted(ts, r, side="right") - 1)) >= 0 else -1
            for ts in model.times
        )
        append(Cut(r, r + 1, anchors))

    integer = False
    # The final LP dual remains valid if the integer pass adds rows.
    proof = None
    for _ in range(MAX_ITERS):
        res = _lp(model.profit, ax, rhs, cols, integer=integer)
        x = np.zeros(n_vars, dtype=np.float64)
        x[cols] = res.x
        violated = model.separate(x, limit)
        new_cuts = [c for c in violated if c not in lookup]
        more = np.array([], dtype=np.int64)
        if not integer:
            # Price every omitted loss, including variables that never
            # enter the working LP. Positive reduced cost can improve it.
            lam = -res.ineqlin.marginals
            red = model.profit.astype(np.float64)
            for j in np.flatnonzero(lam > 1e-9):
                red -= lam[j] * ax[j]
            red[cols] = 0.0
            more = np.flatnonzero(red > 1e-7)
            if len(more) > 128:
                more = more[np.argsort(-red[more], kind="stable")[:128]]
        if new_cuts or len(more):
            cols = np.concatenate((cols, more))
            for c in new_cuts:
                append(c)
            continue
        if violated:
            raise RuntimeError("repeated violated inequality")
        if not integer:
            proof = _build_terms(cuts, lam)
        if np.any(np.abs(x-np.rint(x)) > 1e-7):
            if integer:
                raise RuntimeError("nonintegral witness")
            integer = True
            continue
        scale, terms = proof
        choices = np.flatnonzero(x > .5)
        weights = [(Cut(r, u, tuple(anchors)), w) for w, r, u, anchors in terms]
        upper = model.dual_bound(limit, scale, weights)
        total = int(model.profit[choices].sum())
        if total != upper:
            raise RuntimeError(f"integral value {total} differs from exact upper bound {upper}")
        return dict(selected=choices.tolist(), scale=scale, terms=terms)
    raise RuntimeError(f"certificate search hit iteration cap {MAX_ITERS}")


if __name__ == "__main__":
    audit_savings.main(producer=propose)
