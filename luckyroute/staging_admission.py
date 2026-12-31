"""Demand-based projection admission and CPU trace scorer for LuckyRoute.

All prices and net values use integer hundredths of a wasted read.
Replay runs in O(S * T * L * K) CPU time
with O(S * T * L * K) offline inputs and O(L * W) history.

Reserve is specified in whole wasted reads, and audit outputs are reported in
hundredths of a wasted read, including the origin.

This CPU replay does not execute GPU kernels or mutate hardware caches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

import luckyroute.staging_utility as su


def _validate_training(
    training: Optional[Tuple[Sequence[int], Sequence[int]]],
    length: int,
) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    if training is None:
        return None
    if not isinstance(training, (tuple, list)) or len(training) != 2:
        raise ValueError("training must be None or a (gross, volume) pair")
    gross_seq, volume_seq = training
    if not isinstance(gross_seq, Sequence) or not isinstance(volume_seq, Sequence):
        raise ValueError("training gross and volume must be sequences")
    if isinstance(gross_seq, (str, bytes)) or isinstance(volume_seq, (str, bytes)):
        raise ValueError("training gross and volume must not be str/bytes")
    if len(gross_seq) != length or len(volume_seq) != length:
        raise ValueError("training sequences must have length L")
    gross_out = []
    vol_out = []
    for g_val, v_val in zip(gross_seq, volume_seq):
        if not su._is_strict_int(g_val):
            raise ValueError("training gross entries must be int")
        if not su._is_strict_int(v_val) or v_val < 0:
            raise ValueError("training volume entries must be non-negative int")
        gross_out.append(int(g_val))
        vol_out.append(int(v_val))
    return tuple(gross_out), tuple(vol_out)


@dataclass
class _LayerGate:
    """Per-layer streaming O(1) rolling-window demand decision state."""

    window: int
    train_gross: int
    train_volume: int
    cost: int
    has_training: bool
    prev_projected: bool = False
    rolling_sum: int = 0

    def __post_init__(self) -> None:
        self._history: deque[int] = deque()

    def should_project(self, t: int, budget: int, choice_opt: int) -> bool:
        if choice_opt <= 0:
            return False
        if not self.has_training:
            return True
        if budget == 0:
            return False
        if self.cost > 0 and t > 0 and self.train_volume > 0 and self.window != 0:
            win_len = t if t < self.window else self.window
            return self.train_gross * self.rolling_sum > self.cost * self.train_volume * win_len
        return True

    def observe_demand(self, demand: int) -> None:
        if not self.has_training or self.window == 0:
            return
        d_int = int(demand)
        self._history.append(d_int)
        self.rolling_sum += d_int
        if len(self._history) > self.window:
            self.rolling_sum -= int(self._history.popleft())


def replay(
    base,
    values,
    hits,
    absent_values,
    absent_hits,
    thresholds,
    choices,
    *,
    benefit,
    cost,
    training=None,
    window=8,
    reserve=None,
    audit=False,
):
    """Return per-span outcomes and gross value and demand by target layer.

    A missing training pair charges every enabled projection. Supply the fit
    pair to gate on prior demand, or use window zero for the credit-only
    control. A skipped projection erases the previous-forecast feature for the following block.

    Reserve is specified in whole wasted reads, and audit outputs are reported in
    hundredths of a wasted read, including the origin.
    """
    if not isinstance(audit, bool):
        raise ValueError("audit must be bool")
    if not isinstance(thresholds, (tuple, list)) or not isinstance(choices, (tuple, list)):
        raise ValueError("thresholds and choices must be tuple or list")
    base_arr, val_arr, hit_arr, thresh_tuple, choice_tuple = su._validate_inputs(
        base, values, hits, thresholds, choices
    )
    _, abs_val_arr, abs_hit_arr, _, _ = su._validate_inputs(
        base, absent_values, absent_hits, thresholds, choices
    )
    if val_arr.shape != abs_val_arr.shape or val_arr.dtype != abs_val_arr.dtype:
        raise ValueError("values and absent_values must have the same shape and dtype")
    benefit_int = su._validate_benefit_cost("benefit", benefit)
    cost_int = su._validate_benefit_cost("cost", cost)
    window_int = su._validate_benefit_cost("window", window)
    reserve_int: Optional[int] = None
    if reserve is not None:
        reserve_int = su._validate_benefit_cost("reserve", reserve)
        if training is None:
            raise ValueError("reserve requires training != None")
    if choice_tuple is None:
        raise ValueError("choices must be provided")

    l_cnt = val_arr.shape[2]
    frozen_training = _validate_training(training, l_cnt)

    thresh_arr = np.asarray(thresh_tuple, dtype=val_arr.dtype)
    cutoff = thresh_arr[list(choice_tuple)][None, None, :, None]

    sizes = (val_arr > cutoff).sum(-1).tolist()
    prefix = np.cumsum(hit_arr, axis=-1).tolist()
    abs_sizes = (abs_val_arr > cutoff).sum(-1).tolist()
    abs_prefix = np.cumsum(abs_hit_arr, axis=-1).tolist()

    gross = [0] * l_cnt
    volume = [0] * l_cnt
    records = []
    has_training = frozen_training is not None

    for s, b_s in enumerate(base_arr.tolist()):
        u_prior = 0
        hits_total = 0
        waste_total = 0
        projections_total = 0
        balance100 = 0
        min_pending100 = 0
        min_resolved100 = 0
        gates = [
            _LayerGate(
                window=window_int,
                train_gross=frozen_training[0][j] if frozen_training else 0,
                train_volume=frozen_training[1][j] if frozen_training else 0,
                cost=cost_int,
                has_training=has_training,
            )
            for j in range(l_cnt)
        ]
        for t, b_t in enumerate(b_s):
            u_prior += int(b_t[0])
            for j in range(l_cnt):
                budget = max(0, u_prior // 20 - waste_total)
                gate = gates[j]
                opt = choice_tuple[j]
                allowed = gate.should_project(t, budget, opt)
                if reserve_int is not None and allowed:
                    available = balance100 + 100 * reserve_int - cost_int
                    allowed = available >= 100
                    budget = min(budget, max(0, available // 100))
                if allowed:
                    projections_total += 1
                    use_normal = gate.prev_projected or t == 0 or not has_training
                    size = sizes[s][t][j] if use_normal else abs_sizes[s][t][j]
                    prefix_row = prefix[s][t][j] if use_normal else abs_prefix[s][t][j]
                    take = budget if budget < size else size

                    pending_balance = balance100 - cost_int - 100 * take
                    if reserve_int is not None and pending_balance < -100 * reserve_int:
                        raise AssertionError("pending loss exceeds reserve")
                    if pending_balance < min_pending100:
                        min_pending100 = pending_balance

                    good = int(prefix_row[take - 1]) if take else 0
                    step_waste = take - good
                    hits_total += good
                    waste_total += step_waste
                    step_gross = benefit_int * good - 100 * step_waste
                    gross[j] += step_gross
                    balance100 = balance100 - cost_int + step_gross
                    if balance100 < min_resolved100:
                        min_resolved100 = balance100
                    if waste_total * 20 > u_prior:
                        raise AssertionError("20*W > U")
                    gate.prev_projected = True
                else:
                    gate.prev_projected = False
                target_demand = int(b_t[j + 1])
                volume[j] += target_demand
                u_prior += target_demand
                gate.observe_demand(target_demand)
        j100 = benefit_int * hits_total - 100 * waste_total - cost_int * projections_total
        if balance100 != j100:
            raise AssertionError("balance100 != j100")
        record = {
            "hits": int(hits_total),
            "waste": int(waste_total),
            "projections": int(projections_total),
            "demand": int(u_prior),
            "j100": int(j100),
        }
        if audit:
            record["min_pending100"] = int(min_pending100)
            record["min_resolved100"] = int(min_resolved100)
        records.append(record)
    return records, (tuple(gross), tuple(volume))
