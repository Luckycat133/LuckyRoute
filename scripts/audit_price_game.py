#!/usr/bin/env python3
"""Competitive ratios in an adversarial nested subset of expert requests.

Exact integer minimax for a finite loss grid. Bounds are for deterministic
online algorithms on fixed gate keys, not task quality or model timings.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import finite_price as finite
from luckyroute._safety import atomic_write_text


def excess(k, width, steps, ratio):
    """Maximum guaranteed A - ratio*OPT, scaled by steps*ratio.denominator.

    Rows have weight c/steps with c an integer from zero to steps.
    Each purchase removes that ID from the nested active sets. The state
    is (remaining IDs, cumulative weight capped at one, rounds remaining).
    """
    if (any(type(i) is not int or i < 1 for i in (k, width, steps))
            or k > 64 or width > 64 or steps > 512
            or not isinstance(ratio, Fraction) or ratio < 0):
        raise ValueError("expected k,width<=64, grid<=512 and nonnegative rational ratio")
    p, q = ratio.numerator, ratio.denominator
    if steps*(p+(k+width+1)*q) >= 2**62:
        raise OverflowError("rational search exceeds exact integer range")
    unit = np.arange(steps+1, dtype=np.int64)
    nxt = np.minimum(unit[None, :]+unit[:, None], steps)
    stop = -p*unit
    value = np.broadcast_to(stop, (k+1, steps+1)).copy()
    purchase = np.arange(k+1, dtype=np.int64)[:, None] * (steps*q)
    for _ in range(width):
        # Among all s>=1 bought, min_s s+V(m-s) is the prefix minimum
        # of V(j)-j plus m. The zero-remaining row stays at the terminal
        # payoff, including the nonzero offline payment on earlier rows.
        buy = np.minimum.accumulate(value-purchase, axis=0)[:-1] + purchase[1:]
        for m in range(1, k+1):
            pay = value[m][nxt]+q*unit
            # buy is frozen before this loop, so overwriting row m is safe.
            value[m] = np.maximum(stop, np.minimum(pay, buy[m-1][nxt]).max(axis=1))
    return int(value[k, 0])


def grid_ratio(k, width, steps):
    """Exact minimax threshold. Every terminal ratio has denominator <= steps."""
    excess(k, width, steps, Fraction(0))
    den = 4*steps**2
    lo, hi = 0, width*den  # paying every row costs at most width*OPT
    while hi-lo > 1:
        mid = (lo+hi)//2
        if excess(k, width, steps, Fraction(mid, den)) > 0:
            lo = mid
        else:
            hi = mid
    r = Fraction(hi, den).limit_denominator(steps)
    if not Fraction(lo, den) < r <= Fraction(hi, den) or excess(k, width, steps, r) != 0:
        raise ArithmeticError("failed to isolate an exact game value")
    return r


def audit(k=6, widths=(1, 2, 4, 6, 7, 8, 16), steps=128):
    records = []
    for width in widths:
        bound = grid_ratio(k, width, steps)
        upper = finite.schedule(k, width)
        flat = finite.schedule(k, width, flat=True)
        if (not 1 <= bound <= min(upper.ratio, flat.ratio)
                or width <= k and bound != width):
            raise ArithmeticError("incompatible deterministic bounds")
        records.append(dict(width=width, nested_game=str(bound), lower=float(bound),
                            half_discount=float(flat.ratio), upper=float(upper.ratio),
                            exact_upper=str(upper.ratio), dual_budget=str(upper.verify(k))))
    return {
        "scope": "Fixed-input deterministic online key loss plus unit cost per cold ID. No model runs.",
        "rank": k, "loss_grid_denominator": steps, "bounds": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")

