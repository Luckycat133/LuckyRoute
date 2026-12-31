"""Causal projection admission on frozen forecasts and simulated cache states."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import replay_staging_guard as g
from luckyroute._safety import atomic_write_text
from luckyroute import staging_admission as admission

WINDOWS: Tuple[int, ...] = (0, 1, 4, 8, 16, 64)
FOUR_KEYS: Tuple[str, ...] = ("hits", "waste", "projections", "demand")
SCHEMA: str = "luckyroute.staging_admission.replay.v1"
SCOPE: str = "CPU replay on previously inspected forecasts with hypothetical prices."

rs = g.rs
replay = g.replay
ss = g.ss
su = g.su
cross = g.cross


def _fit_and_normalize(initial, d_mode, v_mode, g_mode, policy):
    fit_spans = rs.exp.FIT
    before = np.stack([replay.pf.lfu_residents(x, initial) for x in d_mode])
    base = (d_mode & ~before).sum(axis=-1)
    recent = np.stack([replay.pf.history_scores(span)[0] > 0 for span in d_mode])
    previous = np.zeros_like(v_mode, dtype=bool)
    previous[:, 1:] = v_mode[:, :-1] > 0

    free = ~before[:, :, 1:]
    available = (v_mode > 0) & free
    cold = d_mode[:, :, 1:] & free

    x_fit = rs.model.features(v_mode, g_mode, initial[1:], recent, previous, available)
    fit_avail = available[:fit_spans]
    n_fit = int(fit_avail.sum())
    y_fit = cold[:fit_spans][fit_avail].astype(np.uint8)
    fitted = np.asarray(rs.model.fit(x_fit[:n_fit], y_fit), dtype="<f4")
    if rs._sha_bytes(fitted.tobytes()) != policy["fit_sha256"]:
        raise ValueError("fit_sha256 mismatch against additive digest")

    def _score_top3(feat_arr):
        s_add = np.zeros(available.shape, dtype=np.float32)
        s_add[available] = np.asarray(rs.model.predict(feat_arr, fitted), dtype=np.float32)
        vals, hits = replay.top(s_add, available, cold)
        return np.asarray(vals[:, :, :, :3], dtype=np.float32).copy(), np.asarray(hits[:, :, :, :3], dtype=bool).copy()

    v_b, h_b = _score_top3(x_fit)
    prev_masked = np.zeros_like(previous, dtype=bool)
    x_absent = rs.model.features(v_mode, g_mode, initial[1:], recent, prev_masked, available)
    absent_values, absent_hits = _score_top3(x_absent)

    if not (np.array_equal(v_b[:, 0], absent_values[:, 0]) and np.array_equal(h_b[:, 0], absent_hits[:, 0])):
        raise ValueError("normal vs absent mismatch at index 0")

    return base, v_b, h_b, absent_values, absent_hits, su.menu(policy["cutoff"])


def cases(
    utility_path: Path = g.UTILITY_REPORT,
    cross_path: Path = g.CROSS_REPORT,
):
    initial, wd, wv, wg = rs.training_wiki()
    z = ss.load(ss.sq.OUTPUT, ss.sq.ARCHIVE)
    if not np.array_equal(initial, z["initial"]):
        raise ValueError("initial mask mismatch between training_wiki and archive")

    util_doc = json.loads(Path(utility_path).read_text(encoding="utf-8"))
    cross_doc = json.loads(Path(cross_path).read_text(encoding="utf-8"))
    util_policies = util_doc["policies"]
    cross_policies = cross_doc["policies"]

    fit_n = rs.exp.FIT
    yielded = {}

    for mi, mode in enumerate(ss.la.MODES):
        key = f"wiki:{mode}"
        w_pol = util_policies[mode]

        arrays = _fit_and_normalize(initial, wd[mi], wv[mi], wg[mi], w_pol)
        yielded[key] = (key, w_pol, *arrays)

    for ci, cname in enumerate(ss.sq.CORPORA):
        for mi, mode in enumerate(ss.la.MODES):
            key = f"{cname}:{mode}"
            c_pol = cross_policies[key]
            cross.verify_frozen(c_pol, util_policies[mode])
            d_cat = np.concatenate([wd[mi, :fit_n], z["demand"][ci, mi]], axis=0)
            v_cat = np.concatenate([wv[mi, :fit_n], z["votes"][ci, mi]], axis=0)
            g_cat = np.concatenate([wg[mi, :fit_n], z["gaps"][ci, mi]], axis=0)
            arrays = _fit_and_normalize(initial, d_cat, v_cat, g_cat, c_pol)
            yielded[key] = (key, c_pol, *arrays)

    if set(yielded.keys()) != set(g.POLICY_KEYS):
        raise ValueError(f"Unexpected policy keys: {sorted(yielded.keys())}")

    for key in g.POLICY_KEYS:
        yield yielded[key]


def _sum_spans(spans: Sequence[Dict[str, int]]) -> Dict[str, int]:
    out = {"hits": 0, "waste": 0, "demand": 0, "projections": 0, "j100": 0, "negative": 0}
    for s in spans:
        for k in FOUR_KEYS:
            out[k] += int(s[k])
        j100 = int(s["j100"])
        out["j100"] += j100
        if j100 < 0:
            out["negative"] += 1
    return out


def _verify_spans(spans: Sequence[Dict[str, int]], benefit: int, cost: int, baseline_proj: Optional[Sequence[int]] = None) -> None:
    for i, s in enumerate(spans):
        hits, waste, proj, demand, j100 = (int(s[k]) for k in (*FOUR_KEYS, "j100"))
        if 20 * waste > demand:
            raise ValueError(f"span {i}: 20*waste ({20 * waste}) > demand ({demand})")
        if j100 != benefit * hits - 100 * waste - cost * proj:
            raise ValueError(f"span {i}: j100 ({j100}) accounting mismatch")
        if baseline_proj is not None and proj > int(baseline_proj[i]):
            raise ValueError(f"span {i}: projections ({proj}) > baseline ({baseline_proj[i]})")


def evaluate() -> Dict[str, Any]:
    raw_cases = list(cases())
    expected_keys = g.POLICY_KEYS
    if len(raw_cases) != 6 or tuple(c[0] for c in raw_cases) != expected_keys:
        raise ValueError(f"expected exact 6 keys {expected_keys}, got {[c[0] for c in raw_cases]}")
    wiki_calib: Dict[str, Tuple[Tuple[np.ndarray, ...], Tuple[Any, ...]]] = {}
    train_cache: Dict[Tuple[str, int, int], Tuple[Any, int, Tuple[Any, ...]]] = {}
    policies: Dict[str, List[Dict[str, Any]]] = {}
    for key, policy, base, values, hits, absent_values, absent_hits, thresholds in raw_cases:
        corpus, mode = key.split(":", 1)
        calib = (base[:4], values[:4], hits[:4], absent_values[:4], absent_hits[:4])
        evaluation = (base[4:], values[4:], hits[4:], absent_values[4:], absent_hits[4:])
        if corpus == "wiki":
            if mode not in wiki_calib:
                wiki_calib[mode] = (tuple(np.copy(a) for a in calib), tuple(thresholds))
        else:
            ref_calib, ref_thresh = wiki_calib[mode]
            if not (all(np.array_equal(a, b) for a, b in zip(calib, ref_calib)) and tuple(thresholds) == ref_thresh):
                raise ValueError(f"{key}: calibration/threshold mismatch vs wiki:{mode}")
        records = policy["records"]
        if len(records) != 12:
            raise ValueError(f"{key}: expected 12 records, got {len(records)}")
        seen_pairs = set()
        key_entries: List[Dict[str, Any]] = []
        for rec in records:
            benefit, cost = int(rec["benefit"]), int(rec["cost"])
            if (benefit, cost) in seen_pairs:
                raise ValueError(f"{key}: duplicate price pair {(benefit, cost)}")
            seen_pairs.add((benefit, cost))
            choices = tuple(rec["choices"])
            per_span = rec["per_span"]
            if len(per_span) != 12:
                raise ValueError(f"{key}: expected 12 per_span entries")
            train_key = (mode, benefit, cost)
            if corpus == "wiki":
                if train_key not in train_cache:
                    train_rows, train_state = admission.replay(*calib, thresholds, choices, benefit=benefit, cost=cost)
                    train_cache[train_key] = (train_state, sum(int(r["j100"]) for r in train_rows), choices)
            train_state, cached_train_j100, cached_choices = train_cache[train_key]
            if choices != cached_choices or int(rec["train_actual"]) != cached_train_j100:
                raise ValueError(f"{key}: train_actual or choices mismatch")
            base_spans, _ = admission.replay(*evaluation, thresholds, choices, benefit=benefit, cost=cost)
            if len(base_spans) != 12:
                raise ValueError(f"{key}: expected 12 baseline spans")
            for i, (got, exp) in enumerate(zip(base_spans, per_span)):
                for k in FOUR_KEYS:
                    if int(got[k]) != int(exp[k]):
                        raise ValueError(f"{key}: span {i} {k} mismatch")
            if sum(int(s["j100"]) for s in base_spans) != int(rec["test_actual"]):
                raise ValueError(f"{key}: test_actual mismatch")
            _verify_spans(base_spans, benefit, cost)
            base_proj = [int(s["projections"]) for s in base_spans]
            base_stats = _sum_spans(base_spans)
            by_window: Dict[str, Dict[str, int]] = {}
            open8_spans = []
            for win in WINDOWS:
                audit = win == 8
                new_spans, _ = admission.replay(*evaluation, thresholds, choices, benefit=benefit, cost=cost, training=train_state, window=win, audit=audit)
                _verify_spans(new_spans, benefit, cost, baseline_proj=base_proj)
                by_window[str(win)] = _sum_spans(new_spans)
                if audit:
                    open8_spans = new_spans
            lim8_spans, _ = admission.replay(*evaluation, thresholds, choices, benefit=benefit, cost=cost, training=train_state, window=8, reserve=10, audit=True)
            _verify_spans(lim8_spans, benefit, cost, baseline_proj=base_proj)
            limited_stats = _sum_spans(lim8_spans)
            mask_spans, _ = admission.replay(evaluation[0], evaluation[1], evaluation[2], evaluation[1], evaluation[2], thresholds, choices, benefit=benefit, cost=cost, training=train_state, window=8)
            _verify_spans(mask_spans, benefit, cost, baseline_proj=base_proj)
            mask_stats = _sum_spans(mask_spans)
            open_pending100 = min([0] + [int(s["min_pending100"]) for s in open8_spans])
            open_resolved100 = min([0] + [int(s["min_resolved100"]) for s in open8_spans])
            limited_pending100 = min([0] + [int(s["min_pending100"]) for s in lim8_spans])
            limited_resolved100 = min([0] + [int(s["min_resolved100"]) for s in lim8_spans])
            if not open8_spans or limited_pending100 < -1000:
                raise ValueError(f"{key}: invalid pending balance")
            controls = {
                "mask_hits": int(mask_stats["hits"]),
                "mask_waste": int(mask_stats["waste"]),
                "limited": limited_stats,
                "open_pending100": open_pending100,
                "open_resolved100": open_resolved100,
                "limited_pending100": limited_pending100,
                "limited_resolved100": limited_resolved100,
            }
            key_entries.append({"benefit": benefit, "cost": cost, "global_or_off": rec["global_or_off"], "baseline": base_stats, "by_window": by_window, "controls": controls})

        policies[key] = key_entries
    return {"scope": SCOPE, "schema": SCHEMA, "windows": list(WINDOWS), "policies": policies}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only projection admission study.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        atomic_write_text(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
