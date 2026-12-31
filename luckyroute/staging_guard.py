"""Replay utility with no physical execution; units: hundredths (j100), demand in base units.

Proof sketch:
For each span s, J100 = benefit*hits - 100*waste - cost*projections starts at 0.
When limit is set, slack = 100*limit + J100. Before charging cost on an active target,
if slack < cost + 100, even 1 miss (100 hundredths) plus cost would breach 0, so the
span stops permanently. After charging cost, k_disp is capped by slack_after // 100 so
100*k_disp <= slack_after. When layer_limit is set, each layer j tracks its own
utility J_layer; before charging cost on a non-stopped active layer, if
100*layer_limit + J_layer < cost + 100, layer j retires for the span. After charging
cost, k_disp is also capped by (100*layer_limit + J_layer_after) // 100. Settling
benefit*hits - 100*waste preserves both floors; min_j100 and min_layer_j100 track
running minima.
"""

from __future__ import annotations

import numpy as np

from luckyroute import staging_utility as su


def _compute_prefix_counts(
    val_arr: np.ndarray,
    thresh_arr: tuple[float, ...],
    active_choices: tuple[int, ...],
    l_cnt: int,
) -> tuple[list[bool], list[list[list[int]] | None]]:
    thresh_vals = np.asarray(thresh_arr, dtype=val_arr.dtype)
    layer_thresh = [
        float(thresh_vals[c]) if c != 0 else float("inf") for c in active_choices
    ]
    layer_active = [bool(np.isfinite(th)) for th in layer_thresh]

    prefix_counts: list[list[list[int]] | None] = [None] * l_cnt
    for j, is_act in enumerate(layer_active):
        if is_act:
            mask = val_arr[:, :, j, :] > np.asarray(layer_thresh[j], dtype=val_arr.dtype)
            prefix_counts[j] = mask.sum(axis=2).astype(np.int64).tolist()
    return layer_active, prefix_counts


def replay(
    base: np.ndarray,
    values: np.ndarray,
    success: np.ndarray,
    thresholds: tuple[float, ...] | list[float],
    choices: tuple[int, ...] | list[int],
    *,
    benefit: int,
    cost: int,
    limit: int | None,
    layer_limit: int | None = None,
) -> list[dict[str, int]]:
    """Replay routed choices without physical execution; CPU-only.

    benefit and cost are in integer hundredths of a miss; limit is in whole misses
    per span (None for unlimited). Projection counts are modeled even when no credit.
    """
    base_arr, val_arr, succ_arr, thresh_arr, choice_tuple = su._validate_inputs(
        base, values, success, thresholds, choices
    )
    if choice_tuple is None:
        raise ValueError("choices must not be None")
    benefit_i = su._validate_benefit_cost("benefit", benefit)
    cost_i = su._validate_benefit_cost("cost", cost)
    limit_i = su._validate_benefit_cost("limit", limit) if limit is not None else None
    layer_limit_i = (
        su._validate_benefit_cost("layer_limit", layer_limit)
        if layer_limit is not None
        else None
    )

    s_cnt, t_cnt, l_cnt, _ = val_arr.shape
    layer_active, prefix_counts = _compute_prefix_counts(
        val_arr, thresh_arr, choice_tuple, l_cnt
    )

    succ_lists = succ_arr.tolist()
    base_lists = base_arr.tolist()
    limit_100 = None if limit_i is None else 100 * int(limit_i)
    layer_limit_100 = None if layer_limit_i is None else 100 * int(layer_limit_i)
    results: list[dict[str, int]] = []

    for s in range(s_cnt):
        u_dem = 0
        h_cnt = 0
        w_cnt = 0
        q_cnt = 0
        j100 = 0
        min_j100 = 0
        stopped = 0
        clipped = 0
        retired = 0

        layer_j100 = [0] * l_cnt
        layer_retired = [False] * l_cnt
        min_layer_j100 = 0

        base_s = base_lists[s]
        succ_s = succ_lists[s]

        for t in range(t_cnt):
            u_dem += int(base_s[t][0])
            base_t = base_s[t]
            succ_t = succ_s[t]

            for j in range(l_cnt):
                prior_u_dem = u_dem
                u_dem += int(base_t[j + 1])

                if not layer_active[j] or stopped:
                    continue

                if layer_limit_100 is not None:
                    if not layer_retired[j] and (layer_limit_100 + layer_j100[j]) < (cost_i + 100):
                        layer_retired[j] = True
                        retired += 1
                    if layer_retired[j]:
                        continue

                if limit_100 is not None and (limit_100 + j100) < (cost_i + 100):
                    stopped = 1
                    continue

                q_cnt += 1
                j100 -= cost_i
                if j100 < min_j100:
                    min_j100 = j100

                if layer_limit_100 is not None:
                    layer_j100[j] -= cost_i
                    if layer_j100[j] < min_layer_j100:
                        min_layer_j100 = layer_j100[j]

                elig = int(prefix_counts[j][s][t])  # type: ignore[index]
                cap = (prior_u_dem // 20) - w_cnt
                if cap < 0:
                    raise AssertionError("negative demand cap")
                want = elig if elig < cap else cap

                if limit_100 is None and layer_limit_100 is None:
                    k_disp = want
                else:
                    k_disp = want
                    if limit_100 is not None:
                        slack_cap = (limit_100 + j100) // 100
                        if slack_cap < k_disp:
                            k_disp = slack_cap
                    if layer_limit_100 is not None:
                        layer_cap = (layer_limit_100 + layer_j100[j]) // 100
                        if layer_cap < k_disp:
                            k_disp = layer_cap
                    if want > k_disp:
                        clipped += want - k_disp

                if k_disp < 0 or (w_cnt + k_disp) > (prior_u_dem // 20):
                    raise AssertionError("demand cap violated")
                if limit_100 is not None and (limit_100 + j100) < 100 * k_disp:
                    raise AssertionError("downside cap violated")
                if layer_limit_100 is not None and (layer_limit_100 + layer_j100[j]) < 100 * k_disp:
                    raise AssertionError("layer downside cap violated")

                row_succ = succ_t[j][:k_disp]
                hits_j = sum(row_succ)
                waste_j = k_disp - hits_j

                h_cnt += hits_j
                w_cnt += waste_j
                delta_j = benefit_i * hits_j - 100 * waste_j

                j100 += delta_j
                if j100 < min_j100:
                    min_j100 = j100

                if layer_limit_100 is not None:
                    layer_j100[j] += delta_j
                    if layer_j100[j] < min_layer_j100:
                        min_layer_j100 = layer_j100[j]

                if limit_100 is not None and (limit_100 + j100) < 0:
                    raise AssertionError("global floor violated")
                if layer_limit_100 is not None and (layer_limit_100 + layer_j100[j]) < 0:
                    raise AssertionError("layer floor violated")

        row: dict[str, int] = {
            "hits": int(h_cnt),
            "waste": int(w_cnt),
            "projections": int(q_cnt),
            "demand": int(u_dem),
            "j100": int(j100),
            "min_j100": int(min_j100),
            "stopped": int(stopped),
            "clipped": int(clipped),
        }
        if layer_limit_100 is not None:
            row["retired"] = int(retired)
            row["min_layer_j100"] = int(min_layer_j100)
        results.append(row)
    return results
