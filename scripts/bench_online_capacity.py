"""Synthetic CPU microbenchmark for online capacity controller improvements."""

from __future__ import annotations

import itertools
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute import _online_router as mod

SEED = 20261231


def scalar_observations(self, layer_scores_or_logits, layer_biases, layer_resident_masks, use_entropy_gate: bool):
    assert layer_biases is None and layer_resident_masks is None
    for layer_idx in range(self.n_layers):
        arr = np.asarray(layer_scores_or_logits[layer_idx], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        z = arr
        h_norm, _, _ = mod.compute_normalized_entropy(z, inv_temp=self.gate_cfg.inv_temp)
        k_eff = min(self.topk, self.n_experts - 1)
        part = np.partition(z, -(k_eff + 1), axis=-1)[:, -(k_eff + 1) :]
        part.sort(axis=-1)
        margin = np.maximum(np.mean(part[:, 1:], axis=-1) - part[:, 0], np.float32(0.0))
        exact_top = np.argpartition(-z, self.topk - 1, axis=-1)[:, : self.topk]
        in_ram = self.get_hot_mask(layer_idx)
        base_mr = float(np.mean(~in_ram[exact_top]))
        d_l = float(self.deltas[layer_idx])
        if d_l <= 0.0:
            mr = base_mr
        elif use_entropy_gate:
            sel_idx, _ = self.route_layer(layer_idx=layer_idx, scores_or_logits=arr, slot_table=in_ram, bias=None)
            mr = float(np.mean(~in_ram[sel_idx]))
        else:
            adj = z - np.where(in_ram, np.float32(0.0), np.float32(d_l))[None, :]
            sel_idx = np.argpartition(-adj, self.topk - 1, axis=-1)[:, : self.topk]
            mr = float(np.mean(~in_ram[sel_idx]))
        yield layer_idx, float(np.mean(h_norm)), float(np.mean(margin)), exact_top, base_mr, mr


def _bisection_mirror_capacity(c: np.ndarray, g: np.ndarray, eta: float, total: int, lo: int, hi: int) -> np.ndarray:
    return mod.project_box_simplex_kl(c * np.exp(-eta * g), total, lo, hi)


def _run_trajectory(cfg, frames, entropy: bool, obs_fn, solver_fn, collect_parity: bool = False):
    ctrl = mod.OnlineSelfCalibratingLuckyRoute(cfg)
    caps_h, c_h, d_h = [], [], []
    with mock.patch.object(mod.OnlineSelfCalibratingLuckyRoute, "_observations", obs_fn), mock.patch.object(mod, "_mirror_capacity", solver_fn):
        t0 = time.perf_counter_ns()
        for frame in frames:
            ctrl.step_update(frame, use_entropy_gate=entropy)
            if collect_parity:
                caps_h.append(np.array(ctrl.caps, copy=True))
                c_h.append(np.array(ctrl.c_cont, copy=True))
                d_h.append(np.array(ctrl.deltas, copy=True))
        per_step_us = (time.perf_counter_ns() - t0) / 1000.0 / len(frames)
    return per_step_us, caps_h, c_h, d_h


def _max_diff(a, b, integer: bool = False) -> float:
    arr_a = np.asarray(a, dtype=np.int64 if integer else np.float64)
    arr_b = np.asarray(b, dtype=np.int64 if integer else np.float64)
    return float(np.max(np.abs(arr_a - arr_b)))


def _bench_isolated_solver(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_layers, total, lo, hi, n_cases = 40, 7040, 32, 320, 64
    out = {}
    for eta in (0.14, 3.0):
        c_list = [np.full(n_layers, 176.0, dtype=np.float64) for _ in range(n_cases)]
        g_list = []
        for _ in range(n_cases):
            g = rng.standard_normal(n_layers).astype(np.float64)
            std = float(np.std(g))
            g_list.append(np.zeros_like(g) if std == 0.0 else (g - float(np.mean(g))) / std)
        ref_old = [_bisection_mirror_capacity(c_list[i], g_list[i], eta, total, lo, hi) for i in range(n_cases)]
        ref_new = [mod._mirror_capacity(c_list[i], g_list[i], eta, total, lo, hi) for i in range(n_cases)]
        max_err = 0.0
        for a, b in zip(ref_old, ref_new):
            np.testing.assert_allclose(b, a, rtol=1e-10, atol=2e-8)
            max_err = max(max_err, float(np.max(np.abs(a - b))))
        old_us, new_us, orders = [], [], []
        for r in range(12):
            order = ("old", "new") if (r % 2 == 0) else ("new", "old")
            orders.append(list(order))
            for name in order:
                fn = _bisection_mirror_capacity if name == "old" else mod._mirror_capacity
                t0 = time.perf_counter_ns()
                for i in range(n_cases):
                    fn(c_list[i], g_list[i], eta, total, lo, hi)
                dt_per_input = (time.perf_counter_ns() - t0) / 1000.0 / n_cases
                (old_us if name == "old" else new_us).append(dt_per_input)
        out[f"eta_{eta}"] = {
            "unit": "us_per_input",
            "n_cases": n_cases,
            "orders": orders,
            "old_us": old_us,
            "new_us": new_us,
            "old_median_us": statistics.median(old_us),
            "new_median_us": statistics.median(new_us),
            "max_abs_diff": max_err,
        }
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    shape = (24, 40, 8, 384)
    frames = rng.random(shape, dtype=np.float32) + 0.05
    cfg = mod.OnlineLuckyRouteConfig(n_layers=40, n_experts=384, topk=6, total_slots=7040, cap_lo=32, cap_hi=320, eta_cap=0.14)
    prod_obs = mod.OnlineSelfCalibratingLuckyRoute._observations
    variants = {
        "scalar_bisection": (scalar_observations, _bisection_mirror_capacity),
        "scalar_active": (scalar_observations, mod._mirror_capacity),
        "tiled_active": (prod_obs, mod._mirror_capacity),
    }
    parity, trajectories = {}, {}
    perms = list(itertools.permutations(variants.keys())) * 2
    for entropy in (True, False):
        ekey = f"entropy_{str(entropy).lower()}"
        refs = {k: _run_trajectory(cfg, frames, entropy, *v, collect_parity=True)[1:] for k, v in variants.items()}
        sb_caps, sb_c, sb_d = refs["scalar_bisection"]
        sa_caps, sa_c, sa_d = refs["scalar_active"]
        ta_caps, ta_c, ta_d = refs["tiled_active"]
        d_caps_sb_sa = _max_diff(sb_caps, sa_caps, True) == 0
        d_caps_sa_ta = _max_diff(sa_caps, ta_caps, True) == 0
        d_deltas_sb_sa = _max_diff(sb_d, sa_d) == 0.0
        d_deltas_sa_ta = _max_diff(sa_d, ta_d) == 0.0
        c_diff_sb_sa = _max_diff(sb_c, sa_c)
        c_diff_sa_ta = _max_diff(sa_c, ta_c)
        assert d_caps_sb_sa and d_caps_sa_ta and d_deltas_sb_sa and d_deltas_sa_ta
        assert c_diff_sa_ta == 0.0 and c_diff_sb_sa <= 1e-6
        parity[ekey] = {
            "caps_exact_sb_sa": d_caps_sb_sa, "caps_exact_sa_ta": d_caps_sa_ta,
            "deltas_exact_sb_sa": d_deltas_sb_sa, "deltas_exact_sa_ta": d_deltas_sa_ta,
            "c_cont_max_diff_sb_sa": c_diff_sb_sa, "c_cont_atol_1e_minus_6_sb_sa": c_diff_sb_sa <= 1e-6,
            "c_cont_max_diff_sa_ta": c_diff_sa_ta, "c_cont_exact_sa_ta": c_diff_sa_ta == 0.0,
        }
        rounds, orders = {k: [] for k in variants}, []
        for perm in perms:
            orders.append(list(perm))
            for name in perm:
                us, _, _, _ = _run_trajectory(cfg, frames, entropy, *variants[name], collect_parity=False)
                rounds[name].append(us)
        trajectories[ekey] = {
            "unit": "us_per_step", "orders": orders,
            **{k: {"us": v, "median_us": statistics.median(v)} for k, v in rounds.items()},
        }
    payload = {
        "meta": {
            "seed": SEED, "frames_shape": list(shape), "num_paired_rounds": len(perms), "topk": cfg.topk,
            "timing_units": {"trajectories": "us_per_step", "isolated_solver": "us_per_input"},
            "numpy": np.__version__, "python": sys.version.split()[0], "machine": platform.machine(),
        },
        "parity": parity, "trajectories": trajectories, "isolated_solver": _bench_isolated_solver(SEED),
    }
    sys.stdout.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
