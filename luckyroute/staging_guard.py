from __future__ import annotations
import numpy as np
from luckyroute import staging_utility as su
def _compute_prefix_counts(val_arr: np.ndarray, thresh_arr: tuple[float, ...], active_choices: tuple[int, ...], l_cnt: int) -> tuple[list[bool], list[list[list[int]] | None]]:
    thresh_vals = np.asarray(thresh_arr, dtype=val_arr.dtype)
    layer_thresh = [float(thresh_vals[c]) if c != 0 else float('inf') for c in active_choices]
    layer_active = [bool(np.isfinite(th)) for th in layer_thresh]
    prefix_counts: list[list[list[int]] | None] = [None] * l_cnt
    for j, is_act in enumerate(layer_active):
        if is_act: prefix_counts[j] = (val_arr[:, :, j, :] > np.asarray(layer_thresh[j], dtype=val_arr.dtype)).sum(axis=2).astype(np.int64).tolist()
    return layer_active, prefix_counts
def replay(base: np.ndarray, values: np.ndarray, success: np.ndarray, thresholds: tuple[float, ...] | list[float], choices: tuple[int, ...] | list[int], *, benefit: int, cost: int, limit: int | None, layer_limit: int | None=None) -> list[dict[str, int]]:
    base_arr, val_arr, succ_arr, thresh_arr, choice_tuple = su._validate_inputs(base, values, success, thresholds, choices)
    if choice_tuple is None: raise ValueError('choices must not be None')
    benefit_i, cost_i = su._validate_benefit_cost('benefit', benefit), su._validate_benefit_cost('cost', cost)
    limit_100 = None if limit is None else 100 * su._validate_benefit_cost('limit', limit)
    layer_limit_100 = None if layer_limit is None else 100 * su._validate_benefit_cost('layer_limit', layer_limit)
    s_cnt, t_cnt, l_cnt, _ = val_arr.shape
    layer_active, prefix_counts = _compute_prefix_counts(val_arr, thresh_arr, choice_tuple, l_cnt)
    succ_lists, base_lists, results = succ_arr.tolist(), base_arr.tolist(), []
    for s in range(s_cnt):
        u_dem = h_cnt = w_cnt = q_cnt = j100 = min_j100 = stopped = clipped = retired = min_layer_j100 = 0
        layer_j100, layer_retired, base_s, succ_s = [0] * l_cnt, [False] * l_cnt, base_lists[s], succ_lists[s]
        for t in range(t_cnt):
            u_dem += int(base_s[t][0]); base_t, succ_t = base_s[t], succ_s[t]
            for j in range(l_cnt):
                prior_u_dem = u_dem; u_dem += int(base_t[j + 1])
                if not layer_active[j] or stopped: continue
                if layer_limit_100 is not None:
                    if not layer_retired[j] and layer_limit_100 + layer_j100[j] < cost_i + 100: layer_retired[j] = True; retired += 1
                    if layer_retired[j]: continue
                if limit_100 is not None and limit_100 + j100 < cost_i + 100: stopped = 1; continue
                q_cnt += 1; j100 -= cost_i; min_j100 = min(min_j100, j100)
                if layer_limit_100 is not None: layer_j100[j] -= cost_i; min_layer_j100 = min(min_layer_j100, layer_j100[j])
                elig, cap = int(prefix_counts[j][s][t]), prior_u_dem // 20 - w_cnt
                if cap < 0: raise AssertionError('negative demand cap')
                want = elig if elig < cap else cap; k_disp = want
                if limit_100 is not None or layer_limit_100 is not None:
                    for lim in (limit_100 + j100 if limit_100 is not None else None, layer_limit_100 + layer_j100[j] if layer_limit_100 is not None else None):
                        if lim is not None and lim // 100 < k_disp: k_disp = lim // 100
                    if want > k_disp: clipped += want - k_disp
                if k_disp < 0 or w_cnt + k_disp > prior_u_dem // 20: raise AssertionError('demand cap violated')
                if limit_100 is not None and limit_100 + j100 < 100 * k_disp: raise AssertionError('downside cap violated')
                if layer_limit_100 is not None and layer_limit_100 + layer_j100[j] < 100 * k_disp: raise AssertionError('layer downside cap violated')
                hits_j = sum(succ_t[j][:k_disp]); waste_j = k_disp - hits_j; h_cnt += hits_j; w_cnt += waste_j
                delta_j = benefit_i * hits_j - 100 * waste_j; j100 += delta_j; min_j100 = min(min_j100, j100)
                if layer_limit_100 is not None: layer_j100[j] += delta_j; min_layer_j100 = min(min_layer_j100, layer_j100[j])
                if limit_100 is not None and limit_100 + j100 < 0: raise AssertionError('global floor violated')
                if layer_limit_100 is not None and layer_limit_100 + layer_j100[j] < 0: raise AssertionError('layer floor violated')
        row = {'hits': h_cnt, 'waste': w_cnt, 'projections': q_cnt, 'demand': u_dem, 'j100': j100, 'min_j100': min_j100, 'stopped': stopped, 'clipped': clipped}
        if layer_limit_100 is not None: row['retired'] = retired; row['min_layer_j100'] = min_layer_j100
        results.append(row)
    return results
