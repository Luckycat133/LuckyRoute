from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np
import luckyroute.staging_utility as su

def _validate_training(training: Optional[Tuple[Sequence[int], Sequence[int]]], length: int) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    if training is None: return None
    if not isinstance(training, (tuple, list)) or len(training) != 2: raise ValueError("bad training")
    g_seq, v_seq = training
    if any(not isinstance(s, Sequence) or isinstance(s, (str, bytes)) or len(s) != length for s in (g_seq, v_seq)): raise ValueError("bad training seq")
    gross, vol = [], []
    for g, v in zip(g_seq, v_seq):
        if not su._is_strict_int(g) or not su._is_strict_int(v) or v < 0: raise ValueError("bad training entry")
        gross.append(int(g)); vol.append(int(v))
    return (tuple(gross), tuple(vol))

@dataclass
class _LayerGate:
    window: int; train_gross: int; train_volume: int; cost: int; has_training: bool
    prev_projected: bool = False; rolling_sum: int = 0
    def __post_init__(self) -> None: self._history: deque[int] = deque()
    def should_project(self, t: int, budget: int, choice_opt: int) -> bool:
        if choice_opt <= 0: return False
        if not self.has_training: return True
        if budget == 0: return False
        if self.cost > 0 and t > 0 and self.train_volume > 0 and self.window != 0:
            win_len = t if t < self.window else self.window
            return self.train_gross * self.rolling_sum > self.cost * self.train_volume * win_len
        return True
    def observe_demand(self, demand: int) -> None:
        if not self.has_training or self.window == 0: return
        d = int(demand); self._history.append(d); self.rolling_sum += d
        if len(self._history) > self.window: self.rolling_sum -= int(self._history.popleft())

def replay(base, values, hits, absent_values, absent_hits, thresholds, choices, *, benefit, cost, training=None, window=8, reserve=None, audit=False):
    if not isinstance(audit, bool): raise ValueError("audit must be bool")
    if not isinstance(thresholds, (tuple, list)) or not isinstance(choices, (tuple, list)): raise ValueError("bad thresholds/choices")
    base_arr, val_arr, hit_arr, thresh_tuple, choice_tuple = su._validate_inputs(base, values, hits, thresholds, choices)
    _, abs_val_arr, abs_hit_arr, _, _ = su._validate_inputs(base, absent_values, absent_hits, thresholds, choices)
    if val_arr.shape != abs_val_arr.shape or val_arr.dtype != abs_val_arr.dtype: raise ValueError("shape/dtype mismatch")
    benefit_int, cost_int, window_int = (su._validate_benefit_cost(k, v) for k, v in (("benefit", benefit), ("cost", cost), ("window", window)))
    reserve_int = su._validate_benefit_cost("reserve", reserve) if reserve is not None else None
    if reserve is not None and training is None: raise ValueError("reserve requires training")
    if choice_tuple is None: raise ValueError("choices required")
    l_cnt = val_arr.shape[2]; frozen_training = _validate_training(training, l_cnt); has_training = frozen_training is not None
    cutoff = np.asarray(thresh_tuple, dtype=val_arr.dtype)[list(choice_tuple)][None, None, :, None]
    sizes, prefix = (val_arr > cutoff).sum(-1).tolist(), np.cumsum(hit_arr, axis=-1).tolist()
    abs_sizes, abs_prefix = (abs_val_arr > cutoff).sum(-1).tolist(), np.cumsum(abs_hit_arr, axis=-1).tolist()
    gross, volume, records = [0] * l_cnt, [0] * l_cnt, []
    for s, b_s in enumerate(base_arr.tolist()):
        u_prior = hits_total = waste_total = projections_total = balance100 = min_pending100 = min_resolved100 = 0
        gates = [_LayerGate(window_int, frozen_training[0][j] if frozen_training else 0, frozen_training[1][j] if frozen_training else 0, cost_int, has_training) for j in range(l_cnt)]
        for t, b_t in enumerate(b_s):
            u_prior += int(b_t[0])
            for j in range(l_cnt):
                budget = max(0, u_prior // 20 - waste_total); gate = gates[j]; opt = choice_tuple[j]
                allowed = gate.should_project(t, budget, opt)
                if reserve_int is not None and allowed:
                    available = balance100 + 100 * reserve_int - cost_int; allowed = available >= 100; budget = min(budget, max(0, available // 100))
                if allowed:
                    projections_total += 1; use_normal = gate.prev_projected or t == 0 or not has_training
                    size = sizes[s][t][j] if use_normal else abs_sizes[s][t][j]; prefix_row = prefix[s][t][j] if use_normal else abs_prefix[s][t][j]
                    take = budget if budget < size else size; pending_balance = balance100 - cost_int - 100 * take
                    if reserve_int is not None and pending_balance < -100 * reserve_int: raise AssertionError("pending loss exceeds reserve")
                    min_pending100 = min(min_pending100, pending_balance)
                    good = int(prefix_row[take - 1]) if take else 0; step_waste = take - good; hits_total += good; waste_total += step_waste
                    step_gross = benefit_int * good - 100 * step_waste; gross[j] += step_gross; balance100 = balance100 - cost_int + step_gross
                    min_resolved100 = min(min_resolved100, balance100)
                    if waste_total * 20 > u_prior: raise AssertionError("20*W > U")
                    gate.prev_projected = True
                else: gate.prev_projected = False
                target_demand = int(b_t[j + 1]); volume[j] += target_demand; u_prior += target_demand; gate.observe_demand(target_demand)
        j100 = benefit_int * hits_total - 100 * waste_total - cost_int * projections_total
        if balance100 != j100: raise AssertionError("balance100 != j100")
        rec = {"hits": int(hits_total), "waste": int(waste_total), "projections": int(projections_total), "demand": int(u_prior), "j100": int(j100)}
        if audit: rec.update(min_pending100=int(min_pending100), min_resolved100=int(min_resolved100))
        records.append(rec)
    return (records, (tuple(gross), tuple(volume)))
