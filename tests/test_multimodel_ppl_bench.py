"""Unit tests for benchmarks/multimodel_ppl_bench.py (pure-CPU, no GPU/MLX)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks.multimodel_ppl_bench import (
    MODEL_PRESETS,
    check_preset_assets,
    chunk_token_ids,
    compute_nll_kl_metrics,
)


def test_compute_nll_kl_metrics_exact_vs_perturbed() -> None:
    vocab = 16
    logits_exact = np.zeros((1, 4, vocab), dtype=np.float64)
    logits_exact[0, :, 3] = 10.0
    logp_exact = logits_exact - np.log(np.sum(np.exp(logits_exact), axis=-1, keepdims=True))
    targets = np.array([3, 3, 3, 3], dtype=np.int64)

    exact_metrics = compute_nll_kl_metrics(
        [logp_exact[0]],
        [targets],
        teacher_logprobs_chunks=[logp_exact[0]],
    )
    assert exact_metrics["tokens_evaluated"] == 4
    assert exact_metrics["kl_mean"] == 0.0
    assert exact_metrics["top1_agree_pct"] == 100.0
    assert exact_metrics["top5_agree_pct"] == 100.0

    # Perturbed logits shift mass away from target token 3 -> positive KL & higher PPL.
    logits_pert = np.zeros((4, vocab), dtype=np.float64)
    logits_pert[:, 7] = 10.0
    logp_pert = logits_pert - np.log(np.sum(np.exp(logits_pert), axis=-1, keepdims=True))

    pert_metrics = compute_nll_kl_metrics(
        [logp_pert],
        [targets],
        teacher_logprobs_chunks=[logp_exact[0]],
    )
    assert pert_metrics["kl_mean"] > 0.0
    assert pert_metrics["top1_agree_pct"] == 0.0
    assert pert_metrics["ppl"] > exact_metrics["ppl"]
    expected_nll = -float(logp_pert[0, 3])
    assert math.isclose(pert_metrics["mean_nll"], round(expected_nll, 6), rel_tol=1e-5)


def test_chunk_token_ids_slicing() -> None:
    ids = list(range(20))
    chunks = chunk_token_ids(ids, num_chunks=2, chunk_tokens=5)
    assert len(chunks) == 2
    assert chunks[0] == list(range(0, 6))
    assert chunks[1] == list(range(5, 11))


def test_model_presets_bundle_paths_exist() -> None:
    assert set(MODEL_PRESETS.keys()) == {"glm53", "nano95", "qwen4"}
    for key, preset in MODEL_PRESETS.items():
        bundle_dir = Path(preset["bundle_dir"])
        assert bundle_dir.exists(), f"Missing bundle dir for {key}: {bundle_dir}"
        assert (bundle_dir / "profiles.json").exists(), f"Missing profiles.json for {key}"
        assert preset["default_resident_fraction"] == 0.48


def test_cli_help_and_dry_run_exit_zero(tmp_path: Path) -> None:
    script = Path("/Users/Shared/projects/LuckyRoute/benchmarks/multimodel_ppl_bench.py")

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--dry-run" in help_proc.stdout
    assert "--decode-step" in help_proc.stdout

    dry_proc = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--model-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    payload = json.loads(dry_proc.stdout)
    assert set(payload["models"].keys()) == {"qwen4", "nano95", "glm53"}

    summary = check_preset_assets(["qwen4"], tmp_path, min_chars=1)
    assert summary["models"]["qwen4"]["bundle_exists"] is True


def test_stepped_chunk_evaluation_with_mock_model(monkeypatch) -> None:
    import types
    from benchmarks import multimodel_ppl_bench as bench

    class _FakeArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.shape = arr.shape

        def __getitem__(self, idx) -> "_FakeArray":
            return _FakeArray(self._arr[idx])

        def astype(self, _dtype) -> "_FakeArray":
            return self

        def __sub__(self, other: "_FakeArray") -> "_FakeArray":
            return _FakeArray(self._arr - other._arr)

        def __array__(self, dtype=None, copy=None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype or np.float32)

    class _FakeMx:
        int32 = "int32"
        float32 = "float32"

        @staticmethod
        def array(data, dtype=None) -> _FakeArray:
            return _FakeArray(np.asarray(data, dtype=np.float32))

        @staticmethod
        def logsumexp(arr_obj, axis=-1, keepdims=True) -> _FakeArray:
            a = arr_obj._arr
            m = np.max(a, axis=axis, keepdims=True)
            val = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
            return _FakeArray(val)

        @staticmethod
        def eval(*_args) -> None:
            return None

        @staticmethod
        def clear_cache() -> None:
            return None

    class _FakeModel:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def make_cache(self) -> list:
            return []

        def __call__(self, x_in, cache=None):
            n = int(x_in.shape[1])
            self.calls.append(n)
            logits = np.zeros((1, n, 8), dtype=np.float32)
            logits[:, :, 2] = 5.0
            return _FakeArray(logits)

    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx)
    if "mlx" in sys.modules:
        monkeypatch.setattr(sys.modules["mlx"], "core", _FakeMx)
    model = _FakeModel()
    chunks = [[t % 8 for t in range(9)]]  # 8 target tokens -> 2 steps of 4
    metrics, logp_chunks, tgt_chunks = bench.eval_chunks_nll(model, chunks, decode_step=4)
    assert model.calls == [4, 4]
    assert metrics["tokens_evaluated"] == 8
    assert len(logp_chunks) == 1 and logp_chunks[0].shape == (8, 8)
    assert len(tgt_chunks) == 1 and tgt_chunks[0].shape == (8,)


def test_set_runtime_mode_unwraps_ctx_and_restores_deltas() -> None:
    from benchmarks import multimodel_ppl_bench as bench

    class _FakeCfg:
        def __init__(self, mode: str = "full") -> None:
            self.mode = mode

    class _FakeRuntime:
        def __init__(self) -> None:
            self.cfg = _FakeCfg("full")
            self.mode = "lucky_pareto"
            self.zero_shot_online_enabled = False
            self.static_deltas_enabled = True
            self.deltas = [[0.5, -1.25], [0.25, 0.75]]

    class _FakeLayer:
        def __init__(self, hr: _FakeRuntime) -> None:
            self._luckyroute_ctx = {"hr": hr, "lid": 0, "cache": {}}

    class _FakeModel:
        def __init__(self, layers: list[_FakeLayer]) -> None:
            self._layers = layers

        def modules(self):
            return self._layers

    rt = _FakeRuntime()
    model = _FakeModel([_FakeLayer(rt)])

    info_exact = bench._set_runtime_mode(model, "exact")
    assert info_exact["runtime_count"] == 1
    assert info_exact["modes"] == ["off"]
    assert rt.cfg.mode == "off"

    info_zso = bench._set_runtime_mode(model, "zero_shot_online")
    assert info_zso["runtime_count"] == 1
    assert info_zso["modes"] == ["full"]
    assert info_zso["max_delta"] == 0.0
    assert rt.zero_shot_online_enabled is True
    assert len(rt.deltas) == 2 and all(len(row) == 2 and all(v == 0.0 for v in row) for row in rt.deltas)

    info_cal = bench._set_runtime_mode(model, "calibrated_luckyroute")
    assert info_cal["runtime_count"] == 1
    assert info_cal["modes"] == ["full"]
    assert info_cal["max_delta"] == 1.25
    assert rt.zero_shot_online_enabled is False
    assert rt.deltas == [[0.5, -1.25], [0.25, 0.75]]


