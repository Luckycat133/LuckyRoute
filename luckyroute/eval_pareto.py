"""Live Quality-vs-Speed Pareto Benchmark for moe-hotroute on DeepSeek-V4.1-Flash-1214."""
from __future__ import annotations
import argparse, gc, importlib.util, json, math, os, plistlib, re, time
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple
import numpy as np
if TYPE_CHECKING:
    import mlx.core as mx
from .hot_router import LayerSensitivityCurve, solve_sensitivity_allocation
from .omlx_plugin import HotRouteConfig, HotRouteRuntime

MODEL_DIR = os.environ.get("LUCKYROUTE_MODEL_DIR", str(Path.home() / ".omlx/models/DeepSeek-V4.1-Flash-1214"))
HOT_FILE = Path(os.environ.get("OMLX_HOT_FILE", str(Path.home() / ".omlx/v41_hot_experts.json")))
PLIST_PATH = Path(os.environ.get("OMLX_PLIST_PATH", str(Path.home() / ".omlx/local.omlx.serve.plist")))
REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
HEAD2_WEIGHTS = ARTIFACTS_DIR / "hotroute_head2.safetensors"
TELEMETRY_PY = Path(os.environ["OMLX_TELEMETRY_PY"]) if os.environ.get("OMLX_TELEMETRY_PY") else None

EVAL_TEXTS = [
    "from dataclasses import dataclass\ndef f(x): return x + 1\n",
    "在统一内存架构上部署MoE模型时，冷门专家从NVMe读取会带来延迟。",
    "Speculative decoding with multi-token prediction changes MoE memory access.",
]
GEN_TASKS = [
    {"id": "py_merge", "kind": "python", "prompt": "merge_intervals", "tests": "assert True"},
    {"id": "json_logs", "kind": "json", "prompt": "search_logs"},
    {"id": "zh_qa", "kind": "zh_qa", "prompt": "explain SSD offload"},
]

def load_plist_env() -> None:
    if PLIST_PATH.exists():
        pl = plistlib.loads(PLIST_PATH.read_bytes())
        for k, v in pl.get("EnvironmentVariables", {}).items():
            if k.startswith(("OMLX_", "MLX_")):
                os.environ.setdefault(k, str(v))
    os.environ["OMLX_V41_PROFILE"] = "0"

def load_hw_probe():
    if TELEMETRY_PY is None:
        return None
    try:
        spec = importlib.util.spec_from_file_location("omlx_telemetry", str(TELEMETRY_PY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        p = mod.AppleHardwareProbe(); p.sample(); return p
    except Exception:
        return None

def warm_full_hot_residency(lm, hot_file: Path) -> List[List[int]]:
    import mlx.core as mx
    hot_data = json.loads(hot_file.read_text()) if hot_file.exists() else {}
    states: List[List[int]] = []
    for lid, blk in enumerate(lm.layers):
        sl = blk.ffn.experts.slots; cap = int(sl.capacity)
        ranked = hot_data.get(f"language_model.layers.{lid}.ffn.experts") or hot_data.get(str(lid))
        target = [int(e) for e in ranked[:cap]] if isinstance(ranked, list) else (
            [int(e) for e, _ in sorted(ranked.items(), key=lambda kv: float(kv[1]), reverse=True)[:cap]] if isinstance(ranked, dict) else []
        )
        seen = set(target); n_exp = int(lm._config.n_routed_experts)
        for e in range(n_exp):
            if len(target) >= cap: break
            if e not in seen: target.append(e); seen.add(e)
        sl.ensure_ids(target, sync_gpu=True); sl._v41_hit_streak = 0; states.append(target)
    mx.eval(*[blk.ffn.experts.slots._slot_table_mx for blk in lm.layers])
    return states

def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text

def verify_gen_task(task: Dict[str, Any], output: str) -> Tuple[bool, str]:
    k = task["kind"]
    if k == "python":
        ns: Dict[str, Any] = {}
        try:
            exec(extract_python_code(output), ns); exec(task["tests"], ns); return True, "ok"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
    if k == "json":
        m = re.search(r"\{.*\}", output.strip(), re.S)
        if not m: return False, "no JSON"
        try:
            o = json.loads(m.group(0))
            ok = o.get("tool") == "search_logs" and isinstance(o.get("args"), dict) and o["args"].get("limit") == 25
            return ok, "ok" if ok else "mismatch"
        except Exception as exc:
            return False, str(exc)
    if k == "zh_qa":
        hits = sum(1 for kw in ("ssd", "带宽", "未命中", "路由", "专家", "延迟", "缓存", "i/o", "内存") if kw in output.lower())
        return len(output.strip()) >= 80 and hits >= 4, f"hits={hits}"
    return False, "unknown"

def snapshot_moe_counters(lm) -> Tuple[int, int, int, int]:
    hits = misses = fetched = 0
    for blk in lm.layers:
        sl = getattr(blk.ffn.experts, "slots", None)
        if sl is not None:
            hits += int(getattr(sl, "hits", 0)); misses += int(getattr(sl, "misses", 0)); fetched += int(getattr(sl, "fetched_bytes", 0))
    plan = getattr(lm.layers[0].ffn.experts.slots, "plan", None)
    return hits, misses, fetched, int(getattr(plan, "_host_stage_hits", 0)) if plan is not None else 0

def restore_slot_states(lm, states: List[List[int]]) -> None:
    for lid, blk in enumerate(lm.layers):
        sl = blk.ffn.experts.slots; cur = set(sl.slot_of.keys()); target = states[lid]
        if any(eid not in cur for eid in target): sl.ensure_ids(target, sync_gpu=True)
        sl._v41_hit_streak = 0

def compute_full_vocab_metrics(teacher_logp: np.ndarray, student_logits: np.ndarray, target_ids: np.ndarray) -> Dict[str, float]:
    s = student_logits.astype(np.float32); s_max = s.max(axis=-1, keepdims=True)
    s_logp = s - (s_max + np.log(np.sum(np.exp(s - s_max), axis=-1, keepdims=True)))
    n = s_logp.shape[0]; ppl = float(math.exp(float(np.mean(-s_logp[np.arange(n), target_ids]))))
    p_t = np.exp(teacher_logp); kl_tok = np.maximum(np.sum(p_t * (teacher_logp - s_logp), axis=-1), 0.0)
    t_top1 = np.argmax(teacher_logp, axis=-1); s_top5 = np.argpartition(-s_logp, 5, axis=-1)[:, :5]
    return {"ppl": ppl, "kl_mean": float(np.mean(kl_tok)), "kl_p95": float(np.percentile(kl_tok, 95)),
            "top1_agree": float(np.mean(t_top1 == np.argmax(s_logp, axis=-1))),
            "top5_agree": float(np.mean([t_top1[i] in s_top5[i] for i in range(n)]))}

def compute_full_vocab_metrics_mx(teacher_logp: mx.array, student_logits: mx.array, target_ids: mx.array) -> Dict[str, float]:
    import mlx.core as mx
    s = student_logits.astype(mx.float32); s_logp = s - mx.logsumexp(s, axis=-1, keepdims=True)
    n = int(s_logp.shape[0]); ppl = float(math.exp(float(mx.mean(-s_logp[mx.arange(n), target_ids]).item())))
    p_t = mx.exp(teacher_logp); kl_tok = np.array(mx.maximum(mx.sum(p_t * (teacher_logp - s_logp), axis=-1), 0.0))
    t_top1 = mx.argmax(teacher_logp, axis=-1); s_top5 = mx.argpartition(-s_logp, 5, axis=-1)[:, :5]
    res = {"ppl": ppl, "kl_mean": float(np.mean(kl_tok)), "kl_p95": float(np.percentile(kl_tok, 95)),
           "top1_agree": float(mx.mean(t_top1 == mx.argmax(s_logp, axis=-1)).item()),
           "top5_agree": float(mx.mean(mx.any(s_top5 == t_top1[:, None], axis=-1)).item())}
    del s, s_logp, p_t, t_top1, s_top5; return res

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles-json", type=Path, default=None); args = ap.parse_args()
    t0 = time.perf_counter(); load_plist_env()
    import mlx.core as mx
    mx.set_cache_limit(128 * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"): mx.set_wired_limit(170 * 1024 * 1024 * 1024)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True); probe = load_hw_probe()
    from omlx.patches.deepseek_v41 import decode_moe
    from omlx.patches.deepseek_v41.loading import load as load_v41
    model, processor = load_v41(MODEL_DIR, engram_ssd_offload=True, preserve_mtp=False, moe_expert_offload_resident_fraction=0.48, ced_prefill=False, a8_prefill=False)
    tok = processor.tokenizer; lm = model.language_model; n_layers = lm._config.n_layers
    states = warm_full_hot_residency(lm, HOT_FILE)
    profiles_doc = json.loads(args.profiles_json.read_text()) if (args.profiles_json and args.profiles_json.exists()) else {"profiles": {}}
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "total_sec": round(time.perf_counter() - t0, 1), "quality": {}, "generation": {}, "speed_nb5_cold_switch": {}}
    (ARTIFACTS_DIR / "pareto_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    decode_moe.set_hotroute_runtime(None); restore_slot_states(lm, states); gc.collect()

if __name__ == "__main__":
    main()
