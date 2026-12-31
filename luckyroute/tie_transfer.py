"""Transfer a ranking only where local block counts leave a tie.

This offline mask constructor has no access to active slot tables.
"""
from __future__ import annotations

import numpy as np

from .placement_transfer import _as_int_counts, rank_mask


def tie_transfer(source, chunks, caps, *, rule="agreement"):
    """Select a local optimum, using optional source information at the cutoff.

    Chunks contain counts with shape [probe, layer, expert]. Each chunk
    votes by the sign of within-layer source/local covariance. Disagreement
    leaves ties in expert-ID order. The signed ablation tries reversed order
    when every chunk has negative covariance. A vote measures association
    and has no calibrated confidence interpretation.
    """
    src = _as_int_counts(source, "source", 2)
    rows = _as_int_counts(chunks, "chunks", 3)
    if src.shape != rows.shape[1:] or len(rows) < 2:
        raise ValueError("expected two or more local chunks matching source")
    if rule not in ("prior", "agreement", "signed"):
        raise ValueError("unknown tie rule")
    local = rows.sum(axis=0)
    reference = rank_mask(local, caps)
    if rule == "prior":
        direction = np.ones(len(local), dtype=np.int8)
    else:
        # Switch to Python integers when even one sign may overflow.
        experts = src.shape[1]
        bound = int(src.max()) * int(rows.max()) * experts**2
        if bound > np.iinfo(np.int64).max:
            src, rows = src.astype(object), rows.astype(object)
        dots = experts * (src * rows).sum(axis=-1) - src.sum(axis=-1) * rows.sum(axis=-1)
        direction = (dots > 0).all(axis=0).astype(np.int8)
        if rule == "signed":
            direction -= (dots < 0).all(axis=0).astype(np.int8)
    # lexsort is stable, so the final fallback is the lower expert ID.
    order = np.lexsort((-src.astype(np.int64) * direction[:, None], -local), axis=-1)
    selected = np.zeros_like(reference)
    np.put_along_axis(selected, order, np.arange(local.shape[1]) < np.asarray(caps)[:, None], axis=1)
    if not np.array_equal((selected * local).sum(axis=1), (reference * local).sum(axis=1)):
        raise AssertionError("tie transfer changed measured local cost")
    return selected, direction


def vetted_transfer(source, chunks, caps):
    """Admit a source only if it alone beats the local fit in each probe fold.

    Among blends that never increase a fold cost, minimize total cost. An
    equal total favors the smaller source weight. This is an empirical
    screening rule, with no bound on a future workload.
    """
    from .placement_transfer import DEFAULT_WEIGHTS, _normalize_rows, _blend_scores

    src = _as_int_counts(source, "source", 2)
    rows = _as_int_counts(chunks, "chunks", 3)
    if src.shape != rows.shape[1:] or len(rows) < 2:
        raise ValueError("expected matching source and at least two chunks")
    total = rows.sum(axis=0)
    p = _normalize_rows(src.astype(np.float64), "source")
    weights = np.asarray(DEFAULT_WEIGHTS)
    costs = np.empty((len(rows), len(weights)), dtype=np.int64)
    for i, held in enumerate(rows):
        q = _normalize_rows((total - held).astype(np.float64), "training")
        for j, weight in enumerate(weights):
            mask = rank_mask(_blend_scores(p, q, weight), caps)
            costs[i, j] = held[~mask].sum()
    # Record both decisions from exactly the same validation runs.
    pooled = int(np.argmin(costs.sum(axis=0)))
    passed = bool((costs[:, -1] < costs[:, 0]).all())
    safe = np.flatnonzero((costs <= costs[:, :1]).all(axis=0))
    choice = int(safe[np.argmin(costs[:, safe].sum(axis=0))]) if passed else 0
    q = _normalize_rows(total.astype(np.float64), "full probe")

    def layout(index):
        return rank_mask(_blend_scores(p, q, weights[index]), caps)

    return layout(choice), layout(pooled), {
        "passed": passed, "weight": float(weights[choice]),
        "pooled_weight": float(weights[pooled]),
        "prior_worst_excess": int((costs[:, -1] - costs[:, 0]).max()),
        "chosen_worst_excess": int((costs[:, choice] - costs[:, 0]).max()),
    }


def screened_pool(source, chunks, caps, *, source_blocks, local_blocks):
    """Pool counts if the source recovers over half of local excess coverage.

    Coverage is measured relative to uniform sampling at each layer's cap.
    No guarantee is made about a different workload.
    """
    src = _as_int_counts(source, "source", 2)
    rows = _as_int_counts(chunks, "chunks", 3)
    if (src.shape != rows.shape[1:] or type(source_blocks) is not int
            or type(local_blocks) is not int or min(source_blocks, local_blocks) <= 0):
        raise ValueError("incompatible counts or block totals")
    obs = rows.sum(axis=0)
    if src.max() > source_blocks or obs.max() > local_blocks:
        raise ValueError("a block can contribute at most one hit per expert")
    local = rank_mask(obs, caps)
    source_mask = rank_mask(src, caps)
    n = src.shape[1]
    # Compare scaled integer totals. No bootstrap or independence assumption.
    expected = sum(int(c) * int(x) for c, x in zip(caps, obs.sum(axis=1)))
    best = n * int(obs[local].sum()) - expected
    gain = n * int(obs[source_mask].sum()) - expected
    if not gain <= best or best < 0:
        raise AssertionError("invalid local optimum")
    admitted = 2*gain > best
    if admitted:
        # Equal weight per observed block. At most one pseudo-count per
        # source block, without treating layer popularity as a probability.
        chosen = rank_mask(obs + src, caps)
    else:
        chosen = local
    return chosen, dict(admitted=admitted, excess_fraction=gain/best if best else None,
                        source_share=source_blocks/(source_blocks+local_blocks) if admitted else 0.)

def screened_transfer(source, chunks, caps, *, source_blocks, local_blocks):
    """Select a source weight on held-out local chunks after checking coverage.

    The screen only grants permission to test a prior. Passing it does not
    justify pooling all counts, particularly with partially stale sources.
    Return the fitted mask and a record of the decision, never a slot update.
    """
    from .placement_transfer import transfer

    if np.ndim(chunks) != 3 or len(chunks) < 2:
        raise ValueError("need at least two local chunks to assess transfer")
    local_or_pool, screen = screened_pool(
        source, chunks, caps, source_blocks=source_blocks, local_blocks=local_blocks)
    checks = {"admitted": screen["admitted"], "excess_fraction": screen["excess_fraction"]}
    if not screen["admitted"]:
        return local_or_pool, dict(checks, weight=0., fold_totals={})
    mask, w, totals = transfer(source, chunks, caps)
    return mask, dict(checks, weight=w, fold_totals={str(k): v for k, v in totals.items()})

