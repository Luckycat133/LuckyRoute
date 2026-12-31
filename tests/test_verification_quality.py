"""Pure NumPy CPU unit tests for benchmarks.verification_quality."""
from __future__ import annotations

import math

import numpy as np
import pytest

from benchmarks import verification_quality as vq
from luckyroute import mass_guard
from scripts.bench_verification import UNIFORM_DELTA


def test_spans_validation_and_targets():
    ids = np.arange(100, dtype=np.int64)
    out = vq.spans(ids, n=2, length=8, offset=4, stride=16)
    assert out.shape == (2, 9)
    assert out.dtype == np.dtype("<i8")
    np.testing.assert_array_equal(out[0], np.arange(4, 13))
    np.testing.assert_array_equal(out[1], np.arange(20, 29))
    with pytest.raises(ValueError):
        vq.spans(ids, n=2, length=8, offset=0, stride=8)
    with pytest.raises(ValueError):
        vq.spans(ids, n=2, length=6, offset=0, stride=16)
    with pytest.raises(ValueError):
        vq.spans(ids, n=2, length=8, offset=80, stride=16)


def test_summarize_paired_bootstrap_and_pooled_ppl():
    chunks = [
        {"exact": {"nll": 1.0, "kl": 0.0, "top1": 8, "cold_union": 1, "cold_assignments": 1, "gate_tv": 0.0, "max_gate_tv": 0.0},
         "prefix": {"nll": 1.2, "kl": 0.1, "top1": 7, "cold_union": 2, "cold_assignments": 2, "gate_tv": 0.05, "max_gate_tv": 0.1}},
        {"exact": {"nll": 2.0, "kl": 0.0, "top1": 8, "cold_union": 1, "cold_assignments": 1, "gate_tv": 0.0, "max_gate_tv": 0.0},
         "prefix": {"nll": 1.8, "kl": 0.2, "top1": 6, "cold_union": 2, "cold_assignments": 3, "gate_tv": 0.15, "max_gate_tv": 0.2}},
    ]
    summary = vq.summarize(chunks, length=8)
    rng = np.random.default_rng(702)
    samples = rng.integers(0, 2, size=(10000, 2))
    diff = np.array([0.2, -0.2])
    kl = np.array([0.1, 0.2])
    exp_ci = (100 * np.expm1(np.percentile(diff[samples].mean(axis=1), [2.5, 97.5]))).tolist()
    exp_kl_ci = np.percentile(kl[samples].mean(axis=1), [2.5, 97.5]).tolist()
    assert summary["prefix"]["tokens"] == 16
    assert math.isclose(summary["prefix"]["ppl"], math.exp(1.5), rel_tol=1e-12)
    assert math.isclose(summary["prefix"]["relative_ppl_pct"], 0.0, abs_tol=1e-12)
    assert np.allclose(summary["prefix"]["ppl_change_span_bootstrap_pct"], exp_ci)
    assert np.allclose(summary["prefix"]["kl_span_bootstrap"], exp_kl_ci)
    assert summary["prefix"]["top1_agreement"] == 13 / 16


def _dense_tv(scores_row, ids_a, ids_b, experts):
    p_a = np.zeros(experts, dtype=np.float64)
    p_a[ids_a] = scores_row[ids_a]
    tot_a = p_a.sum()
    if tot_a > 0:
        p_a /= tot_a
    p_b = np.zeros(experts, dtype=np.float64)
    p_b[ids_b] = scores_row[ids_b]
    tot_b = p_b.sum()
    if tot_b > 0:
        p_b /= tot_b
    return 0.5 * float(np.sum(np.abs(p_a - p_b)))


def _oracle_route(mode, z, g, hot, pen, scale, threshold):
    rows, experts = z.shape
    out = np.zeros((rows, vq.K), dtype=np.int64)
    n_hot = int(hot.sum())
    hot_pool = [int(i) for i in np.argsort(-np.where(hot, z[0], -np.inf), kind="stable") if hot[i]]
    for b in range(rows // vq.WIDTH):
        vis = np.zeros(experts, dtype=bool)
        for t in range(vq.WIDTH):
            r = b * vq.WIDTH + t
            order = np.argsort(-z[r], kind="stable")
            exact = order[:vq.K]
            if mode == "exact":
                out[r] = exact
            elif mode == "uniform":
                pen_u = np.float32(UNIFORM_DELTA) * (~hot)
                out[r] = np.argsort(-(z[r] - pen_u), kind="stable")[:vq.K]
            elif mode == "single":
                adj = z[r] - pen
                lead = int(np.argmax(z[r] - scale * pen))
                adj[lead] = -np.inf
                rest = np.argsort(-adj, kind="stable")[:vq.K - 1]
                out[r] = np.concatenate([[lead], rest])
            elif mode == "prefix":
                adj = z[r] - pen
                lead = int(np.argmax(z[r] - scale * pen))
                adj[lead] = -np.inf
                rest = np.argsort(-adj, kind="stable")[:vq.K - 1]
                first = np.concatenate([[lead], rest])
                vis |= np.isin(np.arange(experts), first)
                elig = vis | hot
                out[r] = np.argsort(-np.where(elig, z[r], -np.inf), kind="stable")[:vq.K]
            elif mode == "mass_guard":
                cold_ids = [int(i) for i in exact if not hot[i]]
                hot_ids = [int(i) for i in np.argsort(
                    -np.where(hot, z[r], -np.inf), kind="stable") if hot[i]][:vq.K]
                chosen_j = len(cold_ids)
                for j in range(len(cold_ids) + 1):
                    need_hot = vq.K - j
                    if need_hot > n_hot:
                        continue
                    cand = cold_ids[:j] + hot_ids[:need_hot]
                    if len(set(cand)) < vq.K:
                        continue
                    if _dense_tv(g[r], exact, cand, experts) <= threshold:
                        chosen_j = j
                        break
                cand = cold_ids[:chosen_j] + hot_ids[:vq.K - chosen_j]
                vis |= np.isin(np.arange(experts), cand)
                elig = np.isin(np.arange(experts), cand) | (
                    vis & np.isin(np.arange(experts), exact))
                out[r] = np.argsort(-np.where(elig, z[r], -np.inf), kind="stable")[:vq.K]
    return out


def test_route_matches_oracle_and_dense_tv():
    rng = np.random.default_rng(42)
    rows, experts = 16, 12
    hot = np.zeros(experts, dtype=bool)
    hot[[0, 2, 4, 6, 8]] = True
    pen = rng.uniform(0.0, 0.5, size=experts).astype(np.float32) * (~hot)
    scale = 1.5
    scores = rng.uniform(0.1, 2.0, size=(rows, experts)).astype(np.float32)
    bias = rng.uniform(-0.5, 1.0, size=experts).astype(np.float32)
    z = (scores + bias).astype(np.float32)
    z[:, 1] = z[:, 3]  # force ties resolved by lower IDs
    threshold = 0.35
    for mode in vq.MODES:
        got = vq.route(np, mode, z, scores, hot, pen, scale, threshold)
        exp = _oracle_route(mode, z, scores, hot, pen, scale, threshold)
        np.testing.assert_array_equal(got, exp)
    curve = mass_guard.frontier(z, scores, hot, vq.K, xp=np)
    n_hot = int(hot.sum())
    for r in range(rows):
        for j in range(vq.K + 1):
            if not np.isfinite(curve.tv[r, j]):
                continue
            need_hot = vq.K - j
            if need_hot > n_hot:
                continue
            cand = np.concatenate([curve.cold[r, :j], curve.hot[r, :need_hot]])
            tv = _dense_tv(scores[r], curve.exact[r], cand, experts)
            assert math.isclose(float(curve.tv[r, j]), tv, rel_tol=1e-5, abs_tol=1e-6)
