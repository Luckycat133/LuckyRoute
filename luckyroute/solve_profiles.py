from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from ._safety import atomic_write_text, env_path, read_text_bounded, require_positive_int, safe_topk_indices
from .hot_router import LayerSensitivityCurve, solve_sensitivity_allocation
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = env_path('LUCKYROUTE_DATA_DIR', Path('artifacts/traces/moe_predictor/data'))
ARTIFACTS_DIR = env_path('LUCKYROUTE_ARTIFACTS_DIR', _REPO_ROOT / 'artifacts')
HEAD2_WEIGHTS = ARTIFACTS_DIR / 'hotroute_head2.safetensors'
MEASURED_BLOCK_KL_D035 = {'0-3': 0.12851, '4-7': 0.13218, '8-11': 0.12465, '12-15': 0.07146, '16-19': 0.07748, '20-23': 0.03853, '24-27': 0.01897, '28-31': 0.01074, '32-35': 0.00768, '36-39': 0.00371}
MEASURED_EXACT_KL_D035 = {0: 0.0362, 1: 0.07606, 38: 0.00097, 39: 0.00032}
DEFAULT_KL_GAMMA = 2.361

def _prof(mode: str, deltas, alpha: float, bu: bool = False, rp: bool = False, turbo: bool = False) -> dict:
    d = {'mode': mode, 'deltas': deltas, 'redundancy_alpha': alpha, 'use_head2': mode != 'off', 'batch_union': bu}
    if bu: d['spec_anchor_scale'], d['spec_pos_slope'] = (0.8, 0.18) if turbo else (0.85, 0.15)
    elif rp: d['spec_anchor_scale'], d['spec_pos_slope'] = 1.0, 0.0
    if rp: d['rank_scales'] = [0.55, 0.9, 1.0, 1.0, 1.0, 1.0] if turbo else [0.65, 1.0, 1.0, 1.0, 1.0, 1.0]
    return d

def build_optimal_profiles(data_dir: Path=DATA_DIR, out_path: Path=ARTIFACTS_DIR / 'deepseek_v41_profiles_v2.json', kl_gamma: float=DEFAULT_KL_GAMMA) -> Dict:
    data_dir, out_path = Path(data_dir), Path(out_path)
    meta = json.loads(read_text_bounded(data_dir / 'meta.json'))
    n_layers, topk = require_positive_int(meta['n_layers'], 'n_layers'), require_positive_int(meta['topk'], 'topk')
    gate_b, hot_mask = np.load(data_dir / 'gate_biases_fp32.npy'), np.load(data_dir / 'hot_mask_048.npy')
    delta_grid, miss_grid, miss_saved_probe = [0.0, 0.05, 0.1, 0.15, 0.2, 0.28, 0.38, 0.5, 0.68, 0.9, 1.2], [], []
    for lid in range(n_layers):
        eff0, ram = np.load(data_dir / 'val_prefill' / f'scores_L{lid:02d}.npy').astype(np.float32) + gate_b[lid][None, :], hot_mask[lid].astype(bool)
        row = [float(np.mean(~ram[safe_topk_indices(eff0 if d == 0 else eff0 - np.where(ram[None, :], 0.0, d), topk, axis=-1)])) for d in delta_grid]
        miss_grid.append(row)
        miss_saved_probe.append(max(row[0] - float(np.mean(~ram[safe_topk_indices(eff0 - np.where(ram[None, :], 0.0, 0.35), topk, axis=-1)])), 0.0001))
    layer_kl_d035 = [0.0] * n_layers
    for key, blk_kl in MEASURED_BLOCK_KL_D035.items():
        lo, hi = map(int, key.split('-')); ls = [l for l in range(lo, hi + 1) if l < n_layers]; per_l = blk_kl / max(len(ls), 1)
        for l in ls: layer_kl_d035[l] = MEASURED_EXACT_KL_D035.get(l, per_l)
    curves = [LayerSensitivityCurve(layer=lid, deltas=delta_grid, miss_rates=miss_grid[lid], kl_divs=[float(layer_kl_d035[lid] * (max(miss_grid[lid][0] - md, 0.0) / miss_saved_probe[lid]) ** float(kl_gamma)) if miss_grid[lid][0] > md else 0.0 for md in miss_grid[lid]], top1_agrees=[1.0] * len(delta_grid)) for lid in range(n_layers)]
    base_miss = float(np.mean([r[0] for r in miss_grid]))
    allocs = [(lbl, solve_sensitivity_allocation(curves, base_miss * f)) for lbl, f in [('conservative (-50%)', 0.5), ('balanced     (-70%)', 0.3), ('fast         (-82%)', 0.18), ('aggressive   (-90%)', 0.1)]]
    print(f'[Solve] Val base cold miss = {base_miss * 100:.2f}%')
    for lbl, a in allocs:
        ds = a['deltas']
        print(f"  {lbl}: achieved_miss={a['achieved_avg_miss_rate']*100:5.2f}% | est_sum_KL={a['estimated_sum_kl']:.4f} | L00-03={ds[:4]} | L12-15={ds[12:16]} | L24-27={ds[24:28]} | L36-39={ds[36:]}")
    denom = max(n_layers - 1, 1)
    t_cons, t_bal, t_fast, t_turbo = [[round(a + b * (l / denom) ** p, 3) for l in range(n_layers)] for a, b, p in [(0.06, 0.28, 1.3), (0.1, 0.48, 1.25), (0.18, 0.72, 1.15), (0.24, 0.86, 1.1)]]
    ac, ab, af, aa = [a['deltas'] for _, a in allocs]
    profiles = {'exact': _prof('off', [0.0]*n_layers, 0.0), 'prefetch_only': _prof('prefetch', [0.0]*n_layers, 0.0), 'uniform_d020': _prof('uniform', [0.2]*n_layers, 0.0), 'uniform_d040': _prof('uniform', [0.4]*n_layers, 0.0), 'uniform_d070': _prof('uniform', [0.7]*n_layers, 0.0), 'taper_cons': _prof('calibrated', t_cons, 0.0), 'taper_cons_red': _prof('calibrated', t_cons, 0.45), 'taper_bal': _prof('calibrated', t_bal, 0.0), 'taper_bal_red': _prof('calibrated', t_bal, 0.45), 'taper_bal_bu': _prof('calibrated', t_bal, 0.45, bu=True), 'taper_bal_bu_rp': _prof('calibrated', t_bal, 0.45, bu=True, rp=True), 'taper_fast_red': _prof('calibrated', t_fast, 0.45), 'taper_fast_bu': _prof('calibrated', t_fast, 0.45, bu=True), 'taper_fast_rp': _prof('calibrated', t_fast, 0.45, rp=True), 'taper_fast_bu_rp': _prof('calibrated', t_fast, 0.45, bu=True, rp=True), 'taper_turbo_bu_rp': _prof('calibrated', t_turbo, 0.45, bu=True, rp=True, turbo=True), 'conservative': _prof('calibrated', ac, 0.0), 'balanced': _prof('calibrated', ab, 0.0), 'balanced_red': _prof('calibrated', ab, 0.45), 'balanced_bu': _prof('calibrated', ab, 0.0, bu=True), 'fast': _prof('calibrated', af, 0.0), 'fast_bu': _prof('calibrated', af, 0.0, bu=True), 'aggressive': _prof('calibrated', aa, 0.0), 'aggressive_bu': _prof('calibrated', aa, 0.0, bu=True)}
    doc = {'model': 'DeepSeek-V4.1-Flash-1214', 'n_layers': n_layers, 'head2_weights': str(HEAD2_WEIGHTS), 'layer_sensitivity': [{'layer': lid, 'measured_kl_d035': round(layer_kl_d035[lid], 6), 'val_miss_saved_d035': round(miss_saved_probe[lid], 5), 'kl_per_miss_saved': round(layer_kl_d035[lid] / miss_saved_probe[lid], 5)} for lid in range(n_layers)], 'profiles': profiles}
    atomic_write_text(out_path, json.dumps(doc, indent=2)); print(f'[Solve] Wrote optimal profiles to {out_path}'); return doc
if __name__ == '__main__': build_optimal_profiles()
