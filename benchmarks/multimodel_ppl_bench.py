"""Multi-model live teacher-forced WikiText-2 PPL, KL, and MoE offload hit-rate benchmark.

Evaluates non-DeepSeek frontier MoE families under controlled SSD offload:
  - Qwen4-35B-A3B-oQ4e-mtp (qwen4)
  - NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (nano95)
  - Jundot-GLM-5.3-Flash-oQ4e-mtp (glm53)

Pure-CPU helpers (`load_wikitext2_text`, `chunk_token_ids`, `compute_nll_kl_metrics`)
remain importable without MLX for unit testing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path("/Users/Shared/projects/LuckyRoute")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
BUNDLES_DIR = ARTIFACTS_DIR / "bundles"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
WIKITEXT2_CACHE_FILE = RESULTS_DIR / "_wikitext2_test_prefix.txt"

DEFAULT_MODEL_DIR = "/Volumes/Models/omlx-models"
DEFAULT_RESIDENT_FRACTION = 0.48
DEFAULT_DECODE_STEP = 4
DEFAULT_MODES = ["exact", "calibrated_luckyroute", "zero_shot_online"]
DEFAULT_MODELS = ["qwen4", "nano95", "glm53"]

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "qwen4": {
        "model_id": "Qwen4-35B-A3B-oQ4e-mtp",
        "bundle_dir": BUNDLES_DIR / "Qwen4-35B-A3B-oQ4e-mtp_r48",
        "default_resident_fraction": DEFAULT_RESIDENT_FRACTION,
    },
    "nano95": {
        "model_id": "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "bundle_dir": BUNDLES_DIR / "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r48",
        "default_resident_fraction": DEFAULT_RESIDENT_FRACTION,
    },
    "glm53": {
        "model_id": "Jundot-GLM-5.3-Flash-oQ4e-mtp",
        "bundle_dir": BUNDLES_DIR / "Jundot-GLM-5.3-Flash-oQ4e-mtp_r48",
        "default_resident_fraction": DEFAULT_RESIDENT_FRACTION,
    },
}


def load_wikitext2_text(
    min_chars: int = 30000,
    cache_file: Path = WIKITEXT2_CACHE_FILE,
) -> str:
    """Load cached WikiText-2 test prefix text (pure-CPU, no MLX required)."""
    if cache_file.exists():
        text = cache_file.read_text(encoding="utf-8")
        if len(text) >= min_chars:
            return text
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        parts: List[str] = []
        total = 0
        for row in ds:
            line = row["text"]
            if line.strip():
                parts.append(line)
                total += len(line)
                if total >= min_chars * 2:
                    break
        text = "\n".join(parts)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(text, encoding="utf-8")
        return text
    except ImportError as exc:
        raise RuntimeError(
            f"WikiText-2 cache missing or smaller than {min_chars} chars at {cache_file}."
        ) from exc


def chunk_token_ids(
    token_ids: Sequence[int],
    num_chunks: int,
    chunk_tokens: int,
) -> List[List[int]]:
    """Slice token IDs into overlapping-by-1 teacher-forced chunks."""
    if num_chunks <= 0 or chunk_tokens <= 0:
        return []
    chunks: List[List[int]] = []
    for i in range(num_chunks):
        start = i * chunk_tokens
        end = start + chunk_tokens + 1
        if end > len(token_ids):
            break
        chunks.append([int(t) for t in token_ids[start:end]])
    return chunks


def compute_nll_kl_metrics(
    logprobs_chunks: Sequence[np.ndarray],
    targets_chunks: Sequence[np.ndarray],
    teacher_logprobs_chunks: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute teacher-forced NLL, PPL, and optional KL / Top-1 / Top-5 agreement."""
    total_nll = 0.0
    total_tokens = 0
    total_kl = 0.0
    top1_hits = 0
    top5_hits = 0

    for idx, (logp, targets) in enumerate(zip(logprobs_chunks, targets_chunks)):
        lp = np.asarray(logp, dtype=np.float64)
        tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
        n = lp.shape[0]
        if n == 0:
            continue
        nll_vec = -lp[np.arange(n), tgt]
        total_nll += float(np.sum(nll_vec))
        total_tokens += n

        if teacher_logprobs_chunks is not None:
            t_lp = np.asarray(teacher_logprobs_chunks[idx], dtype=np.float64)
            p_t = np.exp(t_lp)
            kl_vec = np.maximum(np.sum(p_t * (t_lp - lp), axis=-1), 0.0)
            total_kl += float(np.sum(kl_vec))

            t1 = np.argmax(t_lp, axis=-1)
            s1 = np.argmax(lp, axis=-1)
            k = min(5, lp.shape[-1])
            s5 = np.argpartition(-lp, k - 1, axis=-1)[:, :k]
            top1_hits += int(np.sum(t1 == s1))
            top5_hits += int(np.sum(np.any(s5 == t1[:, None], axis=-1)))

    mean_nll = total_nll / max(total_tokens, 1)
    metrics: Dict[str, Any] = {
        "tokens_evaluated": total_tokens,
        "chunks": len(logprobs_chunks),
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 4),
    }
    if teacher_logprobs_chunks is not None and total_tokens > 0:
        metrics["kl_mean"] = round(total_kl / total_tokens, 6)
        metrics["top1_agree_pct"] = round(100.0 * top1_hits / total_tokens, 2)
        metrics["top5_agree_pct"] = round(100.0 * top5_hits / total_tokens, 2)
    return metrics


def check_preset_assets(
    model_keys: Iterable[str],
    model_dir: Path,
    min_chars: int = 1000,
) -> Dict[str, Any]:
    """Verify model directories, bundle files, and WikiText-2 prefix without GPU."""
    prefix_ok = WIKITEXT2_CACHE_FILE.exists() and (
        len(WIKITEXT2_CACHE_FILE.read_text(encoding="utf-8")) >= min_chars
    )
    entries: Dict[str, Any] = {}
    for key in model_keys:
        if key not in MODEL_PRESETS:
            raise KeyError(f"Unknown model preset: {key}")
        preset = MODEL_PRESETS[key]
        bundle_dir = Path(preset["bundle_dir"])
        model_path = model_dir / preset["model_id"]
        profiles_json = bundle_dir / "profiles.json"
        head2_weights = bundle_dir / "head2.safetensors"
        entries[key] = {
            "model_id": preset["model_id"],
            "model_path": str(model_path),
            "model_path_exists": model_path.exists(),
            "config_json_exists": (model_path / "config.json").exists(),
            "bundle_dir": str(bundle_dir),
            "bundle_exists": bundle_dir.exists(),
            "profiles_json_exists": profiles_json.exists(),
            "head2_weights_exists": head2_weights.exists(),
        }
    return {
        "wikitext2_prefix_path": str(WIKITEXT2_CACHE_FILE),
        "wikitext2_prefix_ok": prefix_ok,
        "models": entries,
    }


def _detect_model_type(model_path: Path) -> str:
    cfg_path = model_path / "config.json"
    if not cfg_path.exists():
        return ""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return str(cfg.get("model_type", "")).lower()


def _extract_logits(output: Any) -> Any:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _forward_logits(model: Any, x_in: Any) -> Any:
    try:
        out = model(x_in)
    except TypeError:
        if hasattr(model, "language_model"):
            out = model.language_model(x_in)
        else:
            raise
    logits = _extract_logits(out)
    if logits is None and hasattr(model, "language_model"):
        logits = _extract_logits(model.language_model(x_in))
    return logits


_ORIG_DELTAS_SNAPSHOT: Dict[int, Any] = {}


def _snapshot_deltas(deltas: Any) -> Any:
    if isinstance(deltas, dict):
        return {k: (list(v) if isinstance(v, (list, tuple)) else (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)) for k, v in deltas.items()}
    if isinstance(deltas, np.ndarray):
        return np.array(deltas, copy=True)
    if isinstance(deltas, (list, tuple)):
        return [list(v) if isinstance(v, (list, tuple)) else (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for v in deltas]
    return deltas


def _zero_deltas(deltas: Any) -> Any:
    if isinstance(deltas, dict):
        for k in list(deltas.keys()):
            val = deltas[k]
            if isinstance(val, np.ndarray):
                deltas[k] = np.zeros_like(val)
            elif isinstance(val, (list, tuple)):
                deltas[k] = [0.0] * len(val)
            else:
                deltas[k] = 0.0
        return deltas
    if isinstance(deltas, np.ndarray):
        return np.zeros_like(deltas)
    if isinstance(deltas, (list, tuple)):
        out = []
        for v in deltas:
            if isinstance(v, np.ndarray):
                out.append(np.zeros_like(v))
            elif isinstance(v, (list, tuple)):
                out.append([0.0] * len(v))
            else:
                out.append(0.0)
        return out
    return deltas


def _find_luckyroute_runtimes(model: Any) -> List[Any]:
    runtimes: List[Any] = []
    seen: set[int] = set()
    candidates = [model]
    if hasattr(model, "modules"):
        candidates.extend(model.modules())
    for obj in candidates:
        for attr in ("_luckyroute_ctx", "_hr", "luckyroute_runtime"):
            rt = getattr(obj, attr, None)
            if isinstance(rt, dict) and "hr" in rt and rt["hr"] is not None:
                rt = rt["hr"]
            if rt is not None and id(rt) not in seen:
                seen.add(id(rt))
                runtimes.append(rt)
    return runtimes


def _set_runtime_mode(model: Any, mode: str) -> Dict[str, Any]:
    runtimes = _find_luckyroute_runtimes(model)
    updated = 0
    modes_seen: List[str] = []
    max_delta = 0.0
    for rt in runtimes:
        updated += 1
        rt_id = id(rt)
        if rt_id not in _ORIG_DELTAS_SNAPSHOT and hasattr(rt, "deltas"):
            _ORIG_DELTAS_SNAPSHOT[rt_id] = _snapshot_deltas(getattr(rt, "deltas"))

        cfg = getattr(rt, "cfg", None)
        if mode == "exact":
            if hasattr(rt, "mode"):
                setattr(rt, "mode", "off")
            if cfg is not None and hasattr(cfg, "mode"):
                setattr(cfg, "mode", "off")
            if hasattr(rt, "zero_shot_online_enabled"):
                setattr(rt, "zero_shot_online_enabled", False)
            if hasattr(rt, "static_deltas_enabled"):
                setattr(rt, "static_deltas_enabled", False)
        elif mode == "calibrated_luckyroute":
            if hasattr(rt, "mode"):
                setattr(rt, "mode", "lucky_pareto")
            if cfg is not None and hasattr(cfg, "mode"):
                setattr(cfg, "mode", "full")
            if hasattr(rt, "zero_shot_online_enabled"):
                setattr(rt, "zero_shot_online_enabled", False)
            if hasattr(rt, "static_deltas_enabled"):
                setattr(rt, "static_deltas_enabled", True)
            if rt_id in _ORIG_DELTAS_SNAPSHOT and hasattr(rt, "deltas"):
                setattr(rt, "deltas", _snapshot_deltas(_ORIG_DELTAS_SNAPSHOT[rt_id]))
        elif mode == "zero_shot_online":
            if hasattr(rt, "mode"):
                setattr(rt, "mode", "lucky_pareto")
            if cfg is not None and hasattr(cfg, "mode"):
                setattr(cfg, "mode", "full")
            if hasattr(rt, "zero_shot_online_enabled"):
                setattr(rt, "zero_shot_online_enabled", True)
            if hasattr(rt, "static_deltas_enabled"):
                setattr(rt, "static_deltas_enabled", False)
            if hasattr(rt, "deltas"):
                deltas = getattr(rt, "deltas")
                if isinstance(deltas, dict):
                    _zero_deltas(deltas)
                else:
                    setattr(rt, "deltas", _zero_deltas(deltas))

        cur_mode = getattr(cfg, "mode", getattr(rt, "mode", None))
        if cur_mode is not None:
            modes_seen.append(str(cur_mode))
        deltas = getattr(rt, "deltas", None)
        if isinstance(deltas, dict) and deltas:
            for v in deltas.values():
                if isinstance(v, (list, tuple, np.ndarray)):
                    arr = np.asarray(v, dtype=np.float32)
                    if arr.size > 0:
                        max_delta = max(max_delta, float(np.max(np.abs(arr))))
                else:
                    max_delta = max(max_delta, float(abs(v)))
        elif isinstance(deltas, (list, tuple, np.ndarray)) and len(deltas) > 0:
            arr = np.asarray(deltas, dtype=np.float32)
            if arr.size > 0:
                max_delta = max(max_delta, float(np.max(np.abs(arr))))

    info = {
        "runtime_count": updated,
        "modes": sorted(set(modes_seen)),
        "max_delta": round(max_delta, 6),
    }
    print(f"[LuckyRoute] mode={mode} ctx_count={updated} cfg_modes={info['modes']} max_delta={info['max_delta']}", flush=True)
    if updated > 0:
        if mode == "exact" and info["modes"] != ["off"]:
            raise RuntimeError(f"Expected exact mode cfg_modes==['off'], got {info['modes']}")
        if mode == "calibrated_luckyroute" and info["max_delta"] <= 0.0:
            raise RuntimeError(f"Expected calibrated_luckyroute max_delta > 0.0, got {info['max_delta']}")
    return info


def _make_model_cache(model: Any) -> Any:
    lm = getattr(model, "language_model", model)
    if hasattr(lm, "make_cache"):
        return lm.make_cache()
    try:
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(lm)
    except Exception:
        return None


def _forward_with_cache(model: Any, x_in: Any, cache: Any) -> Any:
    lm = getattr(model, "language_model", model)
    if cache is not None:
        try:
            out = lm(x_in, cache=cache)
            logits = _extract_logits(out)
            if logits is not None:
                return logits
        except TypeError:
            pass
        try:
            out = model(x_in, cache=cache)
            logits = _extract_logits(out)
            if logits is not None:
                return logits
        except TypeError:
            pass
    return _forward_logits(model, x_in)


def eval_chunks_nll(
    model: Any,
    chunks: Sequence[Sequence[int]],
    decode_step: int = DEFAULT_DECODE_STEP,
    teacher_logprobs_chunks: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[Dict[str, Any], List[np.ndarray], List[np.ndarray]]:
    """Evaluate teacher-forced chunks in decode_step blocks with fresh KV cache."""
    import mlx.core as mx

    step = max(1, int(decode_step))
    logp_chunks: List[np.ndarray] = []
    tgt_chunks: List[np.ndarray] = []

    for ids in chunks:
        if len(ids) < 2:
            continue
        x_full = mx.array([list(ids[:-1])], dtype=mx.int32)
        y_tgt = np.array(ids[1:], dtype=np.int64)
        cache = _make_model_cache(model)
        seq_len = int(x_full.shape[1])
        step_logps: List[np.ndarray] = []

        for pos in range(0, seq_len, step):
            x_step = x_full[:, pos : min(pos + step, seq_len)]
            logits = _forward_with_cache(model, x_step, cache)
            logits_f32 = logits.astype(mx.float32)
            logp_mx = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
            mx.eval(logp_mx)
            logp_np = np.array(logp_mx, dtype=np.float32)
            if logp_np.ndim == 3:
                logp_np = logp_np[0]
            step_logps.append(logp_np)
            del x_step, logits, logits_f32, logp_mx

        chunk_logp = np.concatenate(step_logps, axis=0) if step_logps else np.zeros((0, 1), dtype=np.float32)
        logp_chunks.append(chunk_logp)
        tgt_chunks.append(y_tgt)
        del cache, x_full
        mx.clear_cache()

    metrics = compute_nll_kl_metrics(
        logp_chunks,
        tgt_chunks,
        teacher_logprobs_chunks=teacher_logprobs_chunks,
    )
    return metrics, logp_chunks, tgt_chunks


def _snapshot_offload_stats(moe_stats_fn: Any, model: Any) -> Dict[str, Any]:
    if moe_stats_fn is None:
        return {}
    try:
        raw = moe_stats_fn(model)
        return dict(raw) if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _diff_offload_stats(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    if not before or not after:
        return after
    hits_b = float(before.get("hits", before.get("cache_hits", 0)) or 0)
    hits_a = float(after.get("hits", after.get("cache_hits", 0)) or 0)
    misses_b = float(before.get("misses", before.get("cache_misses", 0)) or 0)
    misses_a = float(after.get("misses", after.get("cache_misses", 0)) or 0)
    dh = max(0.0, hits_a - hits_b)
    dm = max(0.0, misses_a - misses_b)
    total = dh + dm
    diff: Dict[str, Any] = {
        "delta_hits": int(dh),
        "delta_misses": int(dm),
    }
    if total > 0:
        diff["hit_rate_pct"] = round(100.0 * dh / total, 2)
    return diff


def _render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# Multi-Model WikiText-2 PPL & Offload Report ({report.get('out_prefix', '')})",
        "",
        f"- Resident fraction: `{report.get('resident_fraction')}`",
        f"- Chunks x tokens: `{report.get('chunks')} x {report.get('chunk_tokens')}`",
        "",
        "| Model | Mode | Tokens | PPL | Mean NLL | KL vs Exact | Top-1 % | Top-5 % | Offload Hit % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key, mdata in report.get("models", {}).items():
        for mode, mres in mdata.get("modes", {}).items():
            if "error" in mres:
                lines.append(f"| {model_key} | {mode} | - | ERR | - | - | - | - | - |")
                continue
            off = mres.get("offload_stats", {})
            lines.append(
                f"| {model_key} | {mode} | {mres.get('tokens_evaluated', '-')} | "
                f"{mres.get('ppl', '-')} | {mres.get('mean_nll', '-')} | "
                f"{mres.get('kl_mean', '-')} | {mres.get('top1_agree_pct', '-')} | "
                f"{mres.get('top5_agree_pct', '-')} | {off.get('hit_rate_pct', '-')} |"
            )
    return "\n".join(lines) + "\n"


def _save_report(report: Dict[str, Any], out_prefix: str) -> Tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{out_prefix}.json"
    md_path = RESULTS_DIR / f"{out_prefix}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    return json_path, md_path


def run_live_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    import mlx.core as mx

    try:
        import omlx.patches as omlx_patches

        if hasattr(omlx_patches, "install_all"):
            omlx_patches.install_all()
    except Exception:
        pass

    try:
        from omlx.utils.model_loading import maybe_apply_pre_load_patches
    except Exception:
        maybe_apply_pre_load_patches = None

    from omlx.patches import moe_expert_offload

    model_dir = Path(args.model_dir)
    text = load_wikitext2_text()

    report: Dict[str, Any] = {
        "out_prefix": args.out_prefix,
        "resident_fraction": args.resident_fraction,
        "chunks": args.chunks,
        "chunk_tokens": args.chunk_tokens,
        "models": {},
    }

    for model_key in args.models:
        preset = MODEL_PRESETS[model_key]
        model_id = preset["model_id"]
        bundle_dir = Path(preset["bundle_dir"])
        model_path = model_dir / model_id
        model_type = _detect_model_type(model_path)

        profiles_json = bundle_dir / "profiles.json"
        if profiles_json.exists():
            os.environ["OMLX_HOTROUTE_PROFILES_JSON"] = str(profiles_json)
        os.environ["OMLX_HOTROUTE_REPO"] = str(REPO_ROOT)
        os.environ["OMLX_HOTROUTE_PROFILE"] = "lucky_pareto"

        if callable(maybe_apply_pre_load_patches):
            try:
                maybe_apply_pre_load_patches(str(model_path), for_vlm=True)
            except TypeError:
                maybe_apply_pre_load_patches(str(model_path))

        if model_type == "qwen4_moe":
            try:
                from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch

                apply_qwen35_moe_router_patch()
            except Exception:
                pass

        if model_type == "mistral_large5":
            from omlx.patches.mistral_large5.loading import load as load_mistral_large5

            model, processor = load_mistral_large5(
                str(model_path),
                lazy=True,
                load_vision=False,
                trust_remote_code=True,
            )
        else:
            from mlx_vlm import load as load_vlm_model

            model, processor = load_vlm_model(
                str(model_path),
                lazy=True,
                trust_remote_code=True,
            )
        tokenizer = getattr(processor, "tokenizer", processor)

        apply_fn = getattr(moe_expert_offload, "apply_moe_expert_offload", None)
        if callable(apply_fn):
            apply_fn(model, str(model_path), args.resident_fraction, mtp_resident=False)

        materialize_fn = getattr(moe_expert_offload, "materialize_offload_state", None)
        if callable(materialize_fn):
            materialize_fn(model)
        mx.eval(model.parameters())

        stats_fn = getattr(moe_expert_offload, "moe_offload_stats", None)
        token_ids = tokenizer.encode(text)
        chunks = chunk_token_ids(token_ids, args.chunks, args.chunk_tokens)
        warmup_ids = token_ids[:129] if len(token_ids) >= 129 else token_ids

        model_report: Dict[str, Any] = {
            "model_id": model_id,
            "model_type": model_type,
            "bundle_dir": str(bundle_dir),
            "modes": {},
        }
        teacher_logprobs: Optional[List[np.ndarray]] = None

        for mode in args.modes:
            _set_runtime_mode(model, mode)
            if len(warmup_ids) > 1:
                wx = mx.array([warmup_ids[:-1]], dtype=mx.int32)
                wlogits = _forward_logits(model, wx)
                mx.eval(wlogits)
                del wx, wlogits
                mx.clear_cache()

            stats_before = _snapshot_offload_stats(stats_fn, model)
            t0 = time.perf_counter()
            logp_chunks: List[np.ndarray] = []
            tgt_chunks: List[np.ndarray] = []

            metrics, logp_chunks, tgt_chunks = eval_chunks_nll(
                model,
                chunks,
                decode_step=args.decode_step,
                teacher_logprobs_chunks=teacher_logprobs if mode != "exact" else None,
            )
            stats_after = _snapshot_offload_stats(stats_fn, model)
            if mode == "exact":
                teacher_logprobs = logp_chunks
            metrics["wall_s"] = round(time.perf_counter() - t0, 2)
            metrics["offload_stats"] = _diff_offload_stats(stats_before, stats_after)
            model_report["modes"][mode] = metrics

        report["models"][model_key] = model_report
        _save_report(report, args.out_prefix)

        del model
        mx.clear_cache()

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate live WikiText-2 PPL, KL, and MoE offload hit rate across frontier MoE presets."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=sorted(MODEL_PRESETS.keys()),
        help="Model preset keys to evaluate.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=["exact", "calibrated_luckyroute", "zero_shot_online"],
        help="Routing/offload modes to evaluate.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Base directory containing oMLX model folders.",
    )
    parser.add_argument(
        "--resident-fraction",
        type=float,
        default=DEFAULT_RESIDENT_FRACTION,
        help="Resident expert fraction for SSD offload.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=4,
        help="Number of WikiText-2 chunks to evaluate.",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=512,
        help="Tokens per WikiText-2 chunk.",
    )
    parser.add_argument(
        "--decode-step",
        type=int,
        default=DEFAULT_DECODE_STEP,
        help="Stepped decode/verify block size (1..16) to exercise LuckyRoute routing.",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="multimodel_wikitext2_ppl",
        help="Output filename prefix under benchmarks/results/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify model directories, bundles, and WikiText-2 prefix without touching GPU/MLX.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        summary = check_preset_assets(args.models, Path(args.model_dir))
        print(json.dumps(summary, indent=2))
        return 0

    report = run_live_benchmark(args)
    json_path, md_path = _save_report(report, args.out_prefix)
    print(f"Saved report to {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
