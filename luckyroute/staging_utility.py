"""Exact staging certificates by span enumeration or a single cut for nested thresholds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from luckyroute._cut_graph import _CutGraph


def _validate_benefit_cost(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, not bool/non-int")
    val = int(value)
    if val < 0:
        raise ValueError(f"{name} must be non-negative")
    return val


def _checked_arrays(
    retained: np.ndarray,
    errors: np.ndarray,
    calls: np.ndarray,
    full_waste: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ret_arr = np.asarray(retained)
    err_arr = np.asarray(errors)
    cal_arr = np.asarray(calls)
    wst_arr = np.asarray(full_waste)

    if ret_arr.ndim != 3 or err_arr.ndim != 3 or cal_arr.ndim != 3:
        raise ValueError("retained, errors, and calls must be 3D arrays (spans, layers, options)")
    if not (ret_arr.shape == err_arr.shape == cal_arr.shape):
        raise ValueError("retained, errors, and calls must have matching shapes")

    spans, layers, options = (int(d) for d in ret_arr.shape)
    if spans < 1 or layers < 1 or options < 1:
        raise ValueError("retained, errors, and calls must have spans >= 1, layers >= 1, options >= 1")

    if wst_arr.ndim != 1 or wst_arr.shape != (spans,):
        raise ValueError("full_waste must be a 1D array of shape (spans,)")

    for arr_name, arr in (("retained", ret_arr), ("errors", err_arr), ("calls", cal_arr), ("full_waste", wst_arr)):
        if arr.dtype == bool or arr.dtype.kind not in "iu":
            raise ValueError(f"{arr_name} must contain integer values")
        if np.any(arr < 0):
            raise ValueError(f"{arr_name} must be non-negative")

    if np.any(ret_arr[:, :, 0] != 0):
        raise ValueError("retained disabled option (index 0) must be zero")
    if np.any(err_arr[:, :, 0] != 0):
        raise ValueError("errors disabled option (index 0) must be zero")
    if np.any(cal_arr[:, :, 0] != 0):
        raise ValueError("calls disabled option (index 0) must be zero")

    return ret_arr, err_arr, cal_arr, wst_arr


def _validate_tables(
    retained: np.ndarray,
    errors: np.ndarray,
    calls: np.ndarray,
    full_waste: np.ndarray,
) -> tuple[tuple[int, int, int], list[list[list[int]]], list[list[list[int]]], list[list[list[int]]], list[int]]:
    ret_arr, err_arr, cal_arr, wst_arr = _checked_arrays(retained, errors, calls, full_waste)
    spans, layers, options = ret_arr.shape
    return (
        (spans, layers, options),
        ret_arr.tolist(),
        err_arr.tolist(),
        cal_arr.tolist(),
        wst_arr.tolist(),
    )


def certified_value(
    retained: np.ndarray,
    errors: np.ndarray,
    calls: np.ndarray,
    full_waste: np.ndarray,
    choices: tuple[int, ...] | list[int],
    *,
    benefit: int,
    cost: int,
) -> int:
    """Compute integer lower bound B on 100 * J (not necessarily equal) for a choice tuple."""
    ben = _validate_benefit_cost("benefit", benefit)
    cst = _validate_benefit_cost("cost", cost)
    (spans, layers, options), ret_list, err_list, cal_list, wst_list = _validate_tables(
        retained, errors, calls, full_waste
    )

    if isinstance(choices, np.ndarray) or not isinstance(choices, (tuple, list)):
        raise ValueError("choices must be a sequence of layer option indices")
    if len(choices) != layers:
        raise ValueError("choices length must equal number of layers")

    choice_idxs: list[int] = []
    for opt in choices:
        if isinstance(opt, bool) or not isinstance(opt, (int, np.integer)):
            raise ValueError("choices entries must be integers")
        idx = int(opt)
        if idx < 0 or idx >= options:
            raise ValueError("choice index out of range")
        choice_idxs.append(idx)

    sum_ret = 0
    sum_cal = 0
    waste_term = 0

    for r in range(spans):
        span_err = 0
        for l, idx in enumerate(choice_idxs):
            sum_ret += ret_list[r][l][idx]
            sum_cal += cal_list[r][l][idx]
            span_err += err_list[r][l][idx]
        cap = wst_list[r]
        waste_term += cap if cap < span_err else span_err

    return ben * sum_ret - cst * sum_cal - 100 * waste_term


def choose(
    retained: np.ndarray,
    errors: np.ndarray,
    calls: np.ndarray,
    full_waste: np.ndarray,
    *,
    benefit: int,
    cost: int,
) -> tuple[int, ...]:
    """Select per-layer option tuple maximizing lower bound B with exact 2^S branch enumeration.

    Ties maximize B, then minimize total calls Q, then pick the lexicographically
    smallest option tuple (disabled option 0 first).
    """
    ben = _validate_benefit_cost("benefit", benefit)
    cst = _validate_benefit_cost("cost", cost)

    arrays = _checked_arrays(retained, errors, calls, full_waste)
    S, L, A = arrays[0].shape
    if S > 12:
        raise ValueError("choose supports at most 12 spans")

    r_max, e_max, c_max, w_max = (
        int(np.max(a)) for a in arrays
    )

    # Bound intermediate sums too. Large counters and prices use unbounded Python integers.
    i64_hi = (1 << 63) - 1
    score_hi = S * L * (ben * r_max + cst * c_max + 100 * e_max) + S * 100 * w_max
    calls_hi = S * L * c_max
    use_i64 = (
        max(ben, cst, S * r_max, S * e_max, calls_hi, score_hi) <= i64_hi
    )
    dtype = np.int64 if use_i64 else object

    ret_arr, err_arr, cal_arr, wst_arr = (
        a.astype(dtype, copy=False) for a in arrays
    )

    sum_ret = ret_arr.sum(axis=0)
    sum_cal = cal_arr.sum(axis=0)
    base = ben * sum_ret - cst * sum_cal

    # Stable sorting makes argmax prefer fewer calls, then the original option index.
    order = np.argsort(sum_cal, axis=1, kind="stable")
    idx = np.arange(L)
    base_ord = base[idx[:, None], order]
    cal_ord = sum_cal[idx[:, None], order]
    err_ord_sla = np.take_along_axis(err_arr, order[None, :, :], axis=2).reshape(S, L * A)
    waste = wst_arr.reshape(S)

    # Memory cap: bound mask blocks to keep working buffers compact.
    block_size = max(1, 131072 // max(1, L * A))
    num_masks = 1 << S
    shifts = np.arange(S, dtype=np.int64)[None, :]
    best_key: tuple[int, int, tuple[int, ...]] | None = None

    for start in range(0, num_masks, block_size):
        masks = np.arange(start, min(start + block_size, num_masks), dtype=np.int64)
        bits = ((masks[:, None] >> shifts) & 1).astype(dtype, copy=False)
        scores = base_ord[None, :, :] - 100 * (bits @ err_ord_sla).reshape(-1, L, A)
        local_idx = np.argmax(scores, axis=2)
        best_scores = np.take_along_axis(scores, local_idx[..., None], axis=2)[..., 0]
        opt_tuple_block = order[idx, local_idx]
        calls_block = np.take_along_axis(
            cal_ord[None, :, :], local_idx[..., None], axis=2
        )[..., 0].sum(axis=1)
        totals = best_scores.sum(axis=1) - 100 * ((1 - bits) @ waste)
        max_total = totals.max()
        for i in np.flatnonzero(totals == max_total):
            cand = (
                -int(max_total),
                int(calls_block[i]),
                tuple(map(int, opt_tuple_block[i])),
            )
            if best_key is None or cand < best_key:
                best_key = cand

    assert best_key is not None
    return best_key[2]


def choose_nested(
    retained: np.ndarray,
    errors: np.ndarray,
    calls: np.ndarray,
    full_waste: np.ndarray,
    *,
    benefit: int,
    cost: int,
) -> tuple[int, ...]:
    """Maximize the certified bound for a nested threshold menu.

    Resolve objective ties by fewer projection calls, then by original option
    indices in lexicographic order. For A options, require the error in each
    layer and span to be nondecreasing in the order [0, A-1, ..., 1].
    Dominance checks remove redundant options before graph construction. Source-side
    prefixes activate layer levels. A source-side span node pays the full
    waste cap to sink, while sink-side spans telescope errors from active
    levels. Supports more than 12 spans.
    """
    ben = _validate_benefit_cost("benefit", benefit)
    cst = _validate_benefit_cost("cost", cost)
    (spans, layers, options), ret_list, err_list, cal_list, wst_list = _validate_tables(
        retained, errors, calls, full_waste
    )

    chain = [0] + list(range(options - 1, 0, -1))
    for span in range(spans):
        for layer in range(layers):
            for idx in range(1, len(chain)):
                if err_list[span][layer][chain[idx]] < err_list[span][layer][chain[idx - 1]]:
                    raise ValueError("errors must be nondecreasing along threshold chain")

    # One call outweighs any option tuple. One objective unit outweighs both tie breakers.
    pow_a = options ** layers
    max_calls_sum = sum(
        max(sum(cal_list[span][layer][opt] for span in range(spans)) for opt in range(options))
        for layer in range(layers)
    )
    scale_m = (1 + max_calls_sum) * pow_a
    all_ret_sum = sum(
        ret_list[span][layer][opt]
        for span in range(spans)
        for layer in range(layers)
        for opt in range(options)
    )
    big_cap = (1 + ben * all_ret_sum) * scale_m + 1

    graph = _CutGraph()
    span_nodes = [graph.node() for _ in range(spans)]
    for span, node_id in enumerate(span_nodes):
        graph.arc(node_id, 1, 100 * scale_m * wst_list[span])

    layer_steps: list[list[tuple[int, int]]] = []
    for layer in range(layers):
        weight_layer = options ** (layers - 1 - layer)
        records: list[tuple[int, int, int]] = []
        for opt in chain[1:]:
            sum_ret = sum(ret_list[span][layer][opt] for span in range(spans))
            sum_call = sum(cal_list[span][layer][opt] for span in range(spans))
            adjusted = int(
                (ben * sum_ret - cst * sum_call) * scale_m
                - sum_call * pow_a
                - opt * weight_layer
            )
            if adjusted <= 0 or (records and adjusted <= records[-1][1]):
                continue
            net = adjusted - 100 * scale_m * sum(err_list[r][layer][opt] for r in range(spans))
            # Prune earlier options dominated in net gain once incremental error costs are paid.
            while records and net >= records[-1][2]:
                records.pop()
            records.append((opt, adjusted, net))
        last_opt = 0
        last_value = 0
        steps: list[tuple[int, int]] = []
        for opt, adjusted, _ in records:
            node = graph.node()
            graph.arc(0, node, adjusted - last_value)
            if steps:
                graph.arc(node, steps[-1][1], big_cap)
            # Each kept step can pay at most its incremental error difference against the prior kept option.
            for span in range(spans):
                diff = err_list[span][layer][opt] - err_list[span][layer][last_opt]
                if diff > 0:
                    graph.arc(node, span_nodes[span], 100 * scale_m * diff)
            last_opt = opt
            last_value = adjusted
            steps.append((opt, node))
        layer_steps.append(steps)

    source_side = graph.source_side()
    chosen: list[int] = []
    for steps in layer_steps:
        picked = 0
        for opt, node_id in steps:
            if node_id in source_side:
                picked = opt
        chosen.append(picked)
    return tuple(chosen)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def menu(cutoff: float) -> tuple[float, ...]:
    """Return shared threshold menu for causal staging.

    Option 0 is math.inf (disabled / no projection), followed by sorted
    strictly greater-than thresholds in [0, 1) (no 1.0 cutoff). Option 1
    matches cutoff when it is not shadowed by a smaller threshold.
    """
    if not _is_real_number(cutoff):
        raise ValueError("cutoff must be a real number")
    t0 = float(cutoff)
    if not math.isfinite(t0) or not (0.0 <= t0 < 1.0):
        raise ValueError("cutoff must be finite and in [0, 1)")

    candidates: list[float] = [t0]
    for j in range(1, 100):
        val = j / 100.0
        if val > t0:
            candidates.append(val)
    for extra in (2.0 / 3.0, 0.8):
        if extra > t0:
            candidates.append(extra)

    extras = sorted(set(candidates))
    return (math.inf, *extras)


def _validate_inputs(
    base: Any,
    values: Any,
    success: Any,
    thresholds: Any,
    choices: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...], tuple[int, ...] | None]:
    if not isinstance(base, np.ndarray) or not isinstance(values, np.ndarray) or not isinstance(success, np.ndarray):
        raise ValueError("base, values, and success must be numpy arrays")
    if base.ndim != 3 or values.ndim != 4 or success.shape != values.shape:
        raise ValueError("invalid array dimensions or shapes")
    if success.dtype != np.bool_:
        raise ValueError("success must have dtype bool")
    if base.dtype == np.bool_ or base.dtype.kind not in "iu":
        raise ValueError("base must be non-boolean integer array")
    if values.dtype not in (np.float32, np.float64):
        raise ValueError("values must be float32 or float64")

    s_cnt, t_cnt, l_cnt_plus_1 = base.shape
    if s_cnt <= 0 or t_cnt <= 0 or l_cnt_plus_1 < 2:
        raise ValueError("S, T, and L must be positive")
    l_cnt = l_cnt_plus_1 - 1
    if values.shape[:3] != (s_cnt, t_cnt, l_cnt) or values.shape[3] <= 0:
        raise ValueError("values shape mismatch")
    if (base < 0).any():
        raise ValueError("base must be non-negative")

    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("values contains NaN or +inf")
    finite_mask = np.isfinite(values)
    if ((values < 0.0) & finite_mask).any() or ((values > 1.0) & finite_mask).any():
        raise ValueError("finite values must be in [0, 1]")
    if np.any(values[:, :, :, :-1] < values[:, :, :, 1:]):
        raise ValueError("values must be descending along candidate axis")

    sentinel_mask = ~finite_mask
    if (success & sentinel_mask).any():
        raise ValueError("success must be False for sentinel entries")

    succ_per_event = success.sum(axis=3)
    if (succ_per_event > base[:, :, 1:]).any():
        raise ValueError("actual successful candidates exceed demand")

    if not isinstance(thresholds, (tuple, list)) or len(thresholds) < 2:
        raise ValueError("thresholds must be a sequence with at least 2 entries")
    for t in thresholds:
        if not _is_real_number(t):
            raise ValueError("thresholds must contain real numbers without bool")
    thresh_tuple = tuple(float(t) for t in thresholds)
    if not math.isinf(thresh_tuple[0]) or thresh_tuple[0] <= 0:
        raise ValueError("thresholds[0] must be +inf")
    for idx in range(1, len(thresh_tuple)):
        ti = thresh_tuple[idx]
        if not math.isfinite(ti) or not (0.0 <= ti <= 1.0):
            raise ValueError("thresholds[1:] must be finite and in [0, 1]")
    for idx in range(1, len(thresh_tuple) - 1):
        if not (thresh_tuple[idx] < thresh_tuple[idx + 1]):
            raise ValueError("thresholds[1:] must be strictly increasing strictly ascending")

    if choices is None:
        return base, values, success, thresh_tuple, None

    if not isinstance(choices, (tuple, list)) or len(choices) != l_cnt:
        raise ValueError("choices must be a tuple/list of length L")
    choice_tuple: list[int] = []
    num_opts = len(thresh_tuple)
    for c in choices:
        if not _is_strict_int(c):
            raise ValueError("choices entries must be integers")
        ci = int(c)
        if ci < 0 or ci >= num_opts:
            raise ValueError("choice index out of range")
        choice_tuple.append(ci)

    return base, values, success, thresh_tuple, tuple(choice_tuple)


def _dispatch(
    base: np.ndarray,
    sizes: np.ndarray,
    success: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Chronological dispatch with strict prior-demand 5% reservation budget.

    At each event (s, t, j), reservation budget is prior_demand // 20,
    and W + take <= prior_demand // 20 must hold (where W is prior failed
    dispatched count). base[:, t, 0] enters prior_demand before j=0;
    base[:, t, j+1] is added only after dispatch.
    """
    s_cnt, t_cnt, l_cnt, b_cnt = sizes.shape[0], sizes.shape[1], sizes.shape[2], success.shape[3]
    taken_mask = np.zeros((s_cnt, t_cnt, l_cnt, b_cnt), dtype=np.bool_)
    succ_cumsum = success.cumsum(axis=3)

    base_list = base.tolist()
    sizes_list = sizes.tolist()
    succ_cumsum_list = succ_cumsum.tolist()

    outcomes: list[dict[str, int]] = []
    for s in range(s_cnt):
        prior_demand = 0
        failed_dispatched = 0
        hits_total = 0
        for t in range(t_cnt):
            prior_demand += int(base_list[s][t][0])
            for j in range(l_cnt):
                budget_cap = prior_demand // 20
                avail_take = budget_cap - failed_dispatched
                if avail_take < 0:
                    raise AssertionError("avail_take < 0")
                offer_size = int(sizes_list[s][t][j])
                take = offer_size if offer_size < avail_take else avail_take
                if take > 0:
                    taken_mask[s, t, j, :take] = True
                    hits_event = int(succ_cumsum_list[s][t][j][take - 1])
                    hits_total += hits_event
                    failed_dispatched += take - hits_event
                prior_demand += int(base_list[s][t][j + 1])

        outcomes.append({
            "hits": int(hits_total),
            "waste": int(failed_dispatched),
            "projections": 0,
            "demand": int(prior_demand),
        })

    return taken_mask, outcomes


def measure(
    base: np.ndarray,
    values: np.ndarray,
    success: np.ndarray,
    thresholds: tuple[float, ...] | list[float],
    choices: tuple[int, ...] | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | list[dict[str, int]]:
    """Measure reference retention/errors/calls (or realized policy outcomes when choices is given).

    Reference retention counts reference dispatch hits inside each threshold mask;
    errors count all candidate failures in the mask (including unexecuted ones).
    """
    base_arr, val_arr, succ_arr, thresh_tuple, choice_tuple = _validate_inputs(
        base, values, success, thresholds, choices
    )
    s_cnt, t_cnt, l_cnt, b_cnt = val_arr.shape
    num_opts = len(thresh_tuple)
    t0 = thresh_tuple[1]

    ref_mask = val_arr > np.array(t0, dtype=val_arr.dtype)
    ref_sizes = ref_mask.sum(axis=3).astype(np.int64)

    if choice_tuple is None:
        taken_mask, _ = _dispatch(base_arr, ref_sizes, succ_arr & ref_mask)
        executed_hits = succ_arr & taken_mask

        retained = np.zeros((s_cnt, l_cnt, num_opts), dtype=np.int64)
        errors = np.zeros((s_cnt, l_cnt, num_opts), dtype=np.int64)
        calls = np.zeros((s_cnt, l_cnt, num_opts), dtype=np.int64)
        full_waste = np.zeros(s_cnt, dtype=np.int64)

        # Option 0: disabled (0 calls, 0 retained, 0 errors)
        calls[:, :, 1:] = t_cnt

        failed_arr = ~succ_arr
        for a in range(1, num_opts):
            opt_mask = val_arr > np.array(thresh_tuple[a], dtype=val_arr.dtype)
            retained[:, :, a] = (executed_hits & opt_mask).sum(axis=(1, 3))
            errors[:, :, a] = (failed_arr & opt_mask).sum(axis=(1, 3))

        # Realized waste from reference dispatch per span
        ref_waste = (taken_mask & failed_arr).sum(axis=(1, 2, 3)).astype(np.int64)
        full_waste[:] = ref_waste
        return retained, errors, calls, full_waste

    # Realized policy outcomes for choices tuple of length L
    chosen_masks = np.zeros((s_cnt, t_cnt, l_cnt, b_cnt), dtype=np.bool_)
    active_layers = 0
    for j, c in enumerate(choice_tuple):
        if c != 0:
            active_layers += 1
            chosen_masks[:, :, j, :] = val_arr[:, :, j, :] > np.array(thresh_tuple[c], dtype=val_arr.dtype)

    chosen_sizes = chosen_masks.sum(axis=3).astype(np.int64)
    _, outcomes = _dispatch(base_arr, chosen_sizes, succ_arr & chosen_masks)
    projections = int(active_layers * t_cnt)
    for item in outcomes:
        item["projections"] = projections
    return outcomes
