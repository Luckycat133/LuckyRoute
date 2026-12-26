"""Offline unit tests for safety helpers, edge cases, and moe_hotroute compatibility."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from luckyroute._safety import (
    atomic_write_text,
    ensure_finite,
    greedy_rank_weighted_topk_row,
    is_strict_int,
    read_text_bounded,
    reject_symlink,
    require_positive_int,
    safe_resolve_under,
    safe_topk_indices,
)
from luckyroute.cli import _detect_model_type, _prepare_isolated_omlx_base, _validate_resident_fraction
from luckyroute.hot_router import (
    LayerSensitivityCurve,
    compute_dynamic_redundancy,
    offline_miss_curve_summary,
    solve_sensitivity_allocation,
)
from luckyroute.prefetch_head import cold_miss_metrics, compute_expert_embeddings, score_activation_np
from luckyroute.solve_profiles import build_optimal_profiles


class TestLuckyRouteSafetyAndCompat(unittest.TestCase):
    def test_is_strict_int_and_positive_int_reject_bool(self) -> None:
        self.assertTrue(is_strict_int(0))
        self.assertTrue(is_strict_int(42))
        self.assertTrue(is_strict_int(np.int32(3)))
        self.assertFalse(is_strict_int(True))
        self.assertFalse(is_strict_int(False))
        self.assertFalse(is_strict_int(np.bool_(True)))
        self.assertFalse(is_strict_int(1.0))

        self.assertEqual(require_positive_int(5, "k"), 5)
        with self.assertRaises(TypeError):
            require_positive_int(True, "k")
        with self.assertRaises(ValueError):
            require_positive_int(0, "k")

    def test_ensure_finite_rejects_nan_and_inf(self) -> None:
        arr = ensure_finite(np.array([1.0, -2.5, 0.0]), "arr")
        self.assertEqual(arr.shape, (3,))
        with self.assertRaises(ValueError):
            ensure_finite(np.array([1.0, np.nan]), "arr")
        with self.assertRaises(ValueError):
            ensure_finite(np.array([1.0, np.inf]), "arr")

    def test_safe_topk_indices_handles_full_k_nan_and_ties(self) -> None:
        scores = np.array([[1.0, 1.0, float("nan"), 0.5], [2.0, -np.inf, 2.0, 1.0]])
        idx_all = safe_topk_indices(scores, topk=4)
        self.assertEqual(idx_all.shape, (2, 4))
        self.assertEqual(idx_all[0].tolist(), [0, 1, 3, 2])
        self.assertEqual(idx_all[1].tolist(), [0, 2, 3, 1])

        with self.assertRaises(TypeError):
            safe_topk_indices(scores, topk=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            safe_topk_indices(scores, topk=5)
        with self.assertRaises(ValueError):
            safe_topk_indices(scores, topk=0)
        with self.assertRaises(ValueError):
            safe_topk_indices(np.zeros((2, 0)), topk=1)

    def test_greedy_rank_weighted_topk_row_sanitizes_nan_and_ties(self) -> None:
        base = np.array([np.nan, 1.0, 1.0, 0.2], dtype=np.float32)
        pen = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        rs = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        out = greedy_rank_weighted_topk_row(base, pen, rs, topk=3)
        self.assertEqual(out.tolist(), [1, 2, 3])
        with self.assertRaises(TypeError):
            greedy_rank_weighted_topk_row(base, pen, rs, topk=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            greedy_rank_weighted_topk_row(base, pen, rs, topk=5)

    def test_hot_router_and_single_layer_profile_edge_cases(self) -> None:
        with self.assertRaises(ValueError):
            solve_sensitivity_allocation([], target_avg_miss_rate=0.1)
        with self.assertRaises(ValueError):
            solve_sensitivity_allocation(
                [LayerSensitivityCurve(0, [], [], [], [])], target_avg_miss_rate=0.1
            )
        c = LayerSensitivityCurve(
            layer=0,
            deltas=[0.0, 0.2, 0.4],
            miss_rates=[0.5, 0.3, 0.2],
            kl_divs=[0.0, float("nan"), 0.05],
            top1_agrees=[1.0, 0.9, 0.8],
        )
        res = solve_sensitivity_allocation([c], target_avg_miss_rate=0.25)
        self.assertAlmostEqual(float(res["achieved_avg_miss_rate"]), 0.2, places=6)

        empty_red = compute_dynamic_redundancy(np.zeros((0, 4)), np.zeros(0, dtype=bool))
        self.assertEqual(empty_red.shape, (0,))
        no_ram = compute_dynamic_redundancy(np.ones((3, 4)), np.zeros(3, dtype=bool))
        self.assertTrue(np.all(no_ram == 0.0))

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            data_dir = tmp_path / "data"
            (data_dir / "val_prefill").mkdir(parents=True)
            (data_dir / "train").mkdir(parents=True)
            atomic_write_text(
                data_dir / "meta.json",
                json.dumps({"n_layers": 1, "topk": 4, "n_experts": 4, "dim": 8}),
            )
            np.save(data_dir / "gate_biases_fp32.npy", np.zeros((1, 4), dtype=np.float32))
            np.save(data_dir / "hot_mask_048.npy", np.array([[True, True, False, False]]))
            np.save(
                data_dir / "val_prefill" / "scores_L00.npy",
                np.array([[1.0, 0.8, 0.6, 0.4]], dtype=np.float32),
            )
            np.save(
                data_dir / "train" / "scores_L00.npy",
                np.array([[1.0, 0.8, 0.6, 0.4], [0.9, 0.7, 0.5, 0.3]], dtype=np.float32),
            )
            np.save(data_dir / "gate_weights_fp16.npy", np.ones((1, 4, 8), dtype=np.float16))

            curve = offline_miss_curve_summary(data_dir, deltas=[0.0, 0.2])
            self.assertAlmostEqual(curve["summary"]["0.000"]["mean_miss_rate"], 0.5, places=6)

            out_prof = tmp_path / "profiles.json"
            doc = build_optimal_profiles(data_dir=data_dir, out_path=out_prof)
            self.assertEqual(doc["n_layers"], 1)
            self.assertTrue(out_prof.is_file())

            embs = compute_expert_embeddings(data_dir, n_layers=1, n_experts=4, emb_dim=8)
            self.assertEqual(embs.shape, (1, 4, 8))
            self.assertTrue(np.all(embs[:, :, 4:] == 0))

    def test_prefetch_head_cpu_metrics_full_topk(self) -> None:
        scores = np.array([[0.2, 0.9, 0.4, 0.7]], dtype=np.float32)
        hot = np.array([True, False, True, False])
        met = cold_miss_metrics(scores, scores, hot, topk=4, pred_k=4)
        self.assertAlmostEqual(met["f1"], 1.0, places=6)
        probs = score_activation_np(scores, "softmax")
        self.assertTrue(np.allclose(probs.sum(axis=-1), 1.0))

    def test_atomic_write_and_symlink_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            target = tmp_path / "out" / "settings.json"
            atomic_write_text(target, '{"ok": true}', mode=0o600)
            self.assertEqual(read_text_bounded(target), '{"ok": true}')

            link = tmp_path / "evil_link.json"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                reject_symlink(link)
            with self.assertRaisesRegex(ValueError, "symlink"):
                atomic_write_text(link, "{}")
            with self.assertRaisesRegex(ValueError, "Path traversal"):
                safe_resolve_under(tmp_path / ".." / "outside.txt", tmp_path)

    def test_cli_validation_and_moe_hotroute_alias(self) -> None:
        self.assertAlmostEqual(_validate_resident_fraction(0.48), 0.48, places=6)
        for bad in (0.0, -0.1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _validate_resident_fraction(bad)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            mdir = tmp_path / "model"
            mdir.mkdir()
            atomic_write_text(mdir / "config.json", '{"text_config": {"model_type": "Qwen4_MoE"}}')
            self.assertEqual(_detect_model_type(mdir), "qwen4_moe")

            bdir = _prepare_isolated_omlx_base(tmp_path / "base", "Qwen4", 0.5, is_deepseek_v41=True)
            ms = json.loads((bdir / "model_settings.json").read_text(encoding="utf-8"))
            self.assertTrue(ms["models"]["Qwen4"]["deepseek_v41_engram_ssd_offload"])

        import luckyroute.hot_router as real_hr
        import moe_hotroute
        from moe_hotroute import hot_router as legacy_hr

        self.assertEqual(moe_hotroute.__version__, "0.1.0")
        self.assertIs(legacy_hr, real_hr)
        importlib.reload(moe_hotroute)
        self.assertEqual(moe_hotroute.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
