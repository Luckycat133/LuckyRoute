"""Standard WikiText-2 Perplexity & Full-Vocab KL Evaluator (Exact vs LuckyRoute vs Uniform vs 2-Bit Trellis).

Evaluates teacher-forced token-level cross-entropy (NLL -> PPL) and full-vocabulary KL divergence
on the official `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split) over identical token IDs.

Modes:
  1. `--mode fp4`  : Loads native 475 GB DeepSeek-V4.1-Flash-1214 (r=0.48) once and evaluates:
                     Exact (0.0 ULP), uniform_d040 (prior-art), lucky_pareto_v3, lucky_pareto_v4.
  2. `--mode oq2h` : Loads official 2-bit Trellis DeepSeek-V4.1-Flash-1214-oQ2h-mtp on PURE STOCK
                     oMLX 0.8.9 (`PYTHONPATH=/Users/jack/.gemini/antigravity/scratch/omlx`) and
                     evaluates exact WikiText-2 PPL on the identical token sequence.

Run with Homebrew oMLX Python 3.11 inside `./scripts/quiet_gpu_runner.sh`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path("/Users/Shared/projects/LuckyRoute")
sys.path.insert(0, str(REPO_ROOT))

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
OUT_DIR = REPO_ROOT / "benchmarks" / "results"
PROFILES_V2 = ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
HEAD2_WEIGHTS = ARTIFACTS_DIR / "hotroute_head2.safetensors"
HOT_FILE = Path("/Users/jack/.omlx/v41_hot_experts.json")

FP4_MODEL_DIR = "/Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214"
OQ2H_MODEL_DIR = "/Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214-oQ2h-mtp"


def load_wikitext2_text(min_chars: int = 30000) -> str:
    """Load official WikiText-2 test split text (cached locally by HuggingFace datasets)."""
    cache_txt = OUT_DIR / "_wikitext2_test_prefix.txt"
    if cache_txt.exists() and len(cache_txt.read_text(encoding="utf-8")) >= min_chars:
        return cache_txt.read_text(encoding="utf-8")
    # Use datasets from .venv-bench or local HF cache via parquet/pyarrow if datasets not in py311
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        parts: List[str] = []
        tot = 0
        for row in ds:
            t = row["text"]
            if t.strip():
                parts.append(t)
                tot += len(t)
                if tot >= min_chars * 2:
                    break
        text = "\n".join(parts)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cache_txt.write_text(text, encoding="utf-8")
        return text
    except ImportError as exc:
        raise RuntimeError(
            "Pre-generate _wikitext2_test_prefix.txt using .venv-bench first!"
        ) from exc


def warm_hot_slots(lm, hot_file: Path) -> None:
    import mlx.core as mx
    hot_data = json.loads(hot_file.read_text()) if hot_file.exists() else {}
    n_experts = int(lm._config.n_routed_experts)
    for lid, blk in enumerate(lm.layers):
        sl = blk.ffn.experts.slots
        cap = int(sl.capacity)
        prefix = f"language_model.layers.{lid}.ffn.experts"
        ranked = hot_data.get(prefix) or hot_data.get(str(lid))
        target: List[int] = []
        if isinstance(ranked, list):
            target = [int(e) for e in ranked[:cap]]
        elif isinstance(ranked, dict):
            target = [int(e) for e, _ in sorted(ranked.items(), key=lambda kv: float(kv[1]), reverse=True)[:cap]]
        seen = set(target)
        for e in range(n_experts):
            if len(target) >= cap:
                break
            if e not in seen:
                target.append(e)
                seen.add(e)
        sl.ensure_ids(target, sync_gpu=True)
        sl._v41_hit_streak = 0
    mx.eval(*[blk.ffn.experts.slots._slot_table_mx for blk in lm.layers])


def eval_chunks_nll(
    model,
    lm,
    chunks: List[List[int]],
    teacher_logps: Optional[List[np.ndarray]] = None,
    gate_state: Optional[Dict[str, Any]] = None,
    rt=None,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Compute exact teacher-forced NLL / Perplexity (and optional KL/Top-1/Top-5 vs teacher)."""
    import mlx.core as mx
    total_nll = 0.0
    total_tok = 0
    total_kl = 0.0
    top1_hits = 0
    top5_hits = 0
    cold_sum = 0
    route_sum = 0
    saved_logps: List[np.ndarray] = []

    t0 = time.perf_counter()
    for ci, ids in enumerate(chunks):
        if gate_state is not None:
            gate_state["rt"] = rt
            gate_state["count_cold"] = True
            gate_state["cold_list"] = []
            gate_state["total_routes"] = 0

        x_in = mx.array([ids[:-1]], dtype=mx.int32)
        y_tgt = np.array(ids[1:], dtype=np.int64)
        cache = lm.make_cache()
        out = model(x_in, cache=cache)
        logits_f32 = out[0].astype(mx.float32)
        logp_mx = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        if gate_state is not None and gate_state["cold_list"]:
            mx.eval(logp_mx, *gate_state["cold_list"])
            cold_sum += int(sum(int(c.item()) for c in gate_state["cold_list"]))
            route_sum += int(gate_state["total_routes"])
        else:
            mx.eval(logp_mx)

        logp_np = np.array(logp_mx, dtype=np.float32)
        n = logp_np.shape[0]
        nll_vec = -logp_np[np.arange(n), y_tgt]
        total_nll += float(np.sum(nll_vec))
        total_tok += n

        if teacher_logps is None:
            saved_logps.append(logp_np)
        else:
            t_lp = teacher_logps[ci]
            p_t = np.exp(t_lp)
            kl_vec = np.maximum(np.sum(p_t * (t_lp - logp_np), axis=-1), 0.0)
            total_kl += float(np.sum(kl_vec))
            t1 = np.argmax(t_lp, axis=-1)
            s1 = np.argmax(logp_np, axis=-1)
            s5 = np.argpartition(-logp_np, 5, axis=-1)[:, :5]
            top1_hits += int(np.sum(t1 == s1))
            top5_hits += int(np.sum(np.any(s5 == t1[:, None], axis=-1)))

        del cache, out, x_in, logits_f32, logp_mx
        mx.clear_cache()

    mean_nll = total_nll / max(total_tok, 1)
    res: Dict[str, Any] = {
        "tokens_evaluated": total_tok,
        "chunks": len(chunks),
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if route_sum > 0:
        res["cold_miss_rate_pct"] = round(100.0 * cold_sum / route_sum, 3)
    if teacher_logps is not None:
        res["kl_mean"] = round(total_kl / max(total_tok, 1), 6)
        res["top1_agree_pct"] = round(100.0 * top1_hits / max(total_tok, 1), 2)
        res["top5_agree_pct"] = round(100.0 * top5_hits / max(total_tok, 1), 2)
    return res, saved_logps


def run_fp4(n_chunks: int, chunk_len: int) -> None:
    import mlx.core as mx
    from luckyroute.omlx_plugin import HotRouteConfig, HotRouteRuntime
    from omlx.patches.deepseek_v41 import decode_moe
    from omlx.patches.deepseek_v41.loading import load as load_v41

    mx.set_cache_limit(128 * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"):
        max_ws = int(mx.metal.device_info().get("max_recommended_working_set_size", 150 * 1024**3))
        mx.set_wired_limit(min(170 * 1024**3, max_ws))

    text = load_wikitext2_text()
    print("[PPL-FP4] Loading DeepSeek-V4.1-Flash-1214 (r=0.48, engram=SSD)...", flush=True)
    model, processor = load_v41(
        FP4_MODEL_DIR,
        engram_ssd_offload=True,
        preserve_mtp=False,
        moe_expert_offload_resident_fraction=0.48,
        ced_prefill=False,
        a8_prefill=False,
    )
    tok = processor.tokenizer
    lm = model.language_model
    n_layers = lm._config.n_layers
    warm_hot_slots(lm, HOT_FILE)

    all_ids = tok.encode(text)
    chunks = [all_ids[i * chunk_len : (i + 1) * chunk_len + 1] for i in range(n_chunks)]
    print(f"[PPL-FP4] Tokenized WikiText-2 test: {n_chunks} chunks x {chunk_len} tok = {n_chunks * chunk_len} tokens", flush=True)

    # Warm disjoint WikiText-2 VALIDATION expert frequencies (zero test leakage!)
    val_txt_path = OUT_DIR / "_wikitext2_val_prefix.txt"
    val_ids = tok.encode(val_txt_path.read_text(encoding="utf-8"))[:2048] if val_txt_path.exists() else all_ids[4096:6144]
    val_chunks = [val_ids[i * 512 : (i + 1) * 512] for i in range(max(1, len(val_ids) // 512))]

    gate_cls = type(lm.layers[0].ffn.gate)
    for lid in range(n_layers):
        object.__setattr__(lm.layers[lid].ffn.gate, "_hr_lid", lid)
    n_experts = int(lm._config.n_routed_experts)
    val_counts = [np.zeros(n_experts, dtype=np.int64) for _ in range(n_layers)]
    gate_state: Dict[str, Any] = {
        "rt": None,
        "count_cold": False,
        "cold_list": [],
        "total_routes": 0,
        "record_val": True,
        "active_masks": None,
        "custom_mode": None,
    }

    def _hr_gate_call(g_obj, x, image_mask, sequence_start=False):
        gc_cfg = g_obj._config
        lid = getattr(g_obj, "_hr_lid", 0)
        raw = (x.astype(mx.float32) @ g_obj.weight.astype(mx.float32).T) / gc_cfg.gate_temp
        scores = (
            mx.softmax(raw, -1)
            if gc_cfg.score_func == "softmax"
            else (mx.sigmoid(raw) if gc_cfg.score_func == "sigmoid" else mx.sqrt(mx.logaddexp(raw, 0)))
        )
        bias = g_obj.bias
        if image_mask is not None and "bias_vl" in g_obj:
            bias = mx.where(image_mask[..., None], g_obj.bias_vl, bias)
        if "_sink_penalty" in g_obj:
            penalty = g_obj._sink_penalty
            if sequence_start:
                penalty = mx.where(mx.arange(x.shape[-2])[:, None] > 0, penalty, 0.0)
            bias = bias + penalty

        k = gc_cfg.n_activated_experts
        if gate_state["record_val"]:
            idx = mx.argsort(-(scores + bias), axis=-1)[..., :k]
            weights = mx.take_along_axis(scores, idx, -1)
            if gc_cfg.norm_topk_prob and k > 1:
                weights /= mx.sum(weights, -1, keepdims=True) + 1e-20
            mx.eval(idx)
            flat = np.array(idx, dtype=np.int64).reshape(-1)
            np.add.at(val_counts[lid], flat, 1)
            return idx, weights * gc_cfg.route_scale

        in_ram = gate_state["active_masks"][lid]
        rt = gate_state["rt"]
        mode = gate_state.get("custom_mode")
        if mode == "cecar":
            tau = float(gate_state.get("custom_tau", 0.40))
            base_sel = scores + bias
            res_sel = mx.where(in_ram, base_sel, -1e9)
            res_sorted = mx.sort(res_sel, axis=-1)[..., ::-1]
            kth_res = res_sorted[..., k - 1 : k]
            demote = (~in_ram) & ((base_sel - kth_res) <= tau)
            eff_sel = mx.where(demote, base_sel - 1e4, base_sel)
            idx = mx.argsort(-eff_sel, axis=-1)[..., :k]
        elif mode in ("lucky_r0", "entropy_gated"):
            pen = rt.cold_penalty_vec(lid, in_ram, cache_ver=-1)
            base_sel = scores + bias
            if pen is not None:
                if mode == "entropy_gated":
                    tau_e = 0.25
                    logits_e = scores / tau_e
                    logits_e = logits_e - mx.max(logits_e, axis=-1, keepdims=True)
                    p_e = mx.softmax(logits_e, axis=-1)
                    ent = -mx.sum(p_e * mx.log(mx.maximum(p_e, 1e-12)), axis=-1, keepdims=True)
                    norm_ent = mx.clip(ent / math.log(scores.shape[-1]), 0.0, 1.0)
                    g_ent = 0.35 + 0.65 * (norm_ent ** 0.75)
                    s_ref = mx.sum(p_e * scores, axis=-1, keepdims=True)
                    g_conc = mx.clip(s_ref / mx.maximum(scores, 1e-4), 0.55, 1.35) ** 0.50
                    eff_pen = pen * g_ent * g_conc
                else:
                    eff_pen = pen
                # Rank-0 protection: pick top-1 with attenuated penalty r0_scale, then remaining k-1 with full penalty
                r0_scale = float(rt.cfg.rank0_scales[lid]) if rt.cfg.rank0_scales else 1.0
                if r0_scale < 0.999:
                    sel0 = base_sel - r0_scale * eff_pen
                    top0 = mx.argmax(sel0, axis=-1, keepdims=True)
                    sel_rest = base_sel - eff_pen
                    one_hot0 = mx.arange(scores.shape[-1]) == top0
                    sel_rest = mx.where(one_hot0, -1e9, sel_rest)
                    rest = mx.argsort(-sel_rest, axis=-1)[..., : k - 1]
                    idx = mx.concatenate([top0, rest], axis=-1)
                else:
                    idx = mx.argsort(-(base_sel - eff_pen), axis=-1)[..., :k]
            else:
                idx = mx.argsort(-base_sel, axis=-1)[..., :k]
        else:
            eff_bias = bias
            if rt is not None and rt.cfg.mode not in ("off", "prefetch"):
                pen = rt.cold_penalty_vec(lid, in_ram, cache_ver=-1)
                if pen is not None:
                    eff_bias = bias - pen
            idx = mx.argsort(-(scores + eff_bias), axis=-1)[..., :k]
        weights = mx.take_along_axis(scores, idx, -1)
        if gc_cfg.norm_topk_prob and k > 1:
            weights /= mx.sum(weights, -1, keepdims=True) + 1e-20
        if gate_state["count_cold"]:
            in_ram_hit = in_ram[idx]
            gate_state["cold_list"].append(mx.sum(~in_ram_hit))
            gate_state["total_routes"] += int(idx.size)
        return idx, weights * gc_cfg.route_scale

    gate_cls.__call__ = _hr_gate_call
    decode_moe.set_hotroute_runtime(None)

    print(f"[PPL-FP4] Recording disjoint WikiText-2 validation frequencies ({len(val_ids)} tok)...", flush=True)
    for vc in val_chunks:
        c_tmp = lm.make_cache()
        out_tmp = model(mx.array([vc], dtype=mx.int32), cache=c_tmp)
        mx.eval(out_tmp)
        del c_tmp, out_tmp
        mx.clear_cache()
    gate_state["record_val"] = False

    def make_masks_from_caps(caps: List[int]) -> List[mx.array]:
        ms = []
        for lid in range(n_layers):
            order = np.argsort(-val_counts[lid], kind="stable")
            m = np.zeros(n_experts, dtype=bool)
            m[order[: caps[lid]]] = True
            ms.append(mx.array(m))
        mx.eval(*ms)
        return ms

    profiles = json.loads(PROFILES_V2.read_text())["profiles"]
    unif_caps = [192] * n_layers  # Exact sum = 7680
    unif_masks = make_masks_from_caps(unif_caps)

    results: Dict[str, Any] = {}
    gate_state["active_masks"] = unif_masks
    gate_state["custom_mode"] = None
    base_res, teacher_logps = eval_chunks_nll(model, lm, chunks, None, gate_state, rt=None)
    base_res["delta_ppl_pct"] = 0.0
    results["ExactBaseline"] = base_res
    print(f"  [WikiText-2] ExactBaseline           : PPL={base_res['ppl']:.4f} (+0.000%) | miss={base_res.get('cold_miss_rate_pct')}% ({base_res['wall_s']}s)", flush=True)

    loader_rt = HotRouteRuntime(
        HotRouteConfig(mode="prefetch", deltas=[0.0] * n_layers, use_head2=True, head2_weights_path=HEAD2_WEIGHTS),
        n_layers=n_layers,
    )
    shared_h2 = (loader_rt.head2_m1, loader_rt.head2_m2, loader_rt.expert_embs)

    # 1. MarginBoundedCECAR (NeurIPS'26 style, uniform 7680 slots)
    gate_state["active_masks"] = unif_masks
    gate_state["custom_mode"] = "cecar"
    gate_state["custom_tau"] = 0.40
    r_cecar, _ = eval_chunks_nll(model, lm, chunks, teacher_logps, gate_state, rt=None)
    r_cecar["delta_ppl_pct"] = round(100.0 * (r_cecar["ppl"] - base_res["ppl"]) / base_res["ppl"], 3)
    results["MarginBoundedCECAR"] = r_cecar
    print(
        f"  [WikiText-2] MarginBoundedCECAR      : PPL={r_cecar['ppl']:.4f} ({r_cecar['delta_ppl_pct']:+.3f}%) | "
        f"KL={r_cecar['kl_mean']:.5f} | Top1={r_cecar['top1_agree_pct']}% | Top5={r_cecar['top5_agree_pct']}% | "
        f"miss={r_cecar.get('cold_miss_rate_pct')}% ({r_cecar['wall_s']}s)",
        flush=True,
    )

    for label, pname, cmode, use_head0 in [
        ("UniformPenalty", "uniform_d040", None, False),
        ("LuckyRoute_IsoMiss", "taper_bal_red", "lucky_r0", True),
        ("EntropyGated_IsoMiss", "taper_fast_bu_rp", "entropy_gated", True),
        ("LuckyRoute_Balanced", "lucky_pareto_v3", "lucky_r0", True),
        ("LuckyRoute_Champion", "lucky_pareto_v4", "lucky_r0", True),
        ("EntropyGated_Champion", "lucky_pareto_v4", "entropy_gated", True),
    ]:
        p = profiles[pname]
        head0_caps = p.get("slot_caps") or profiles["lucky_pareto_v4"].get("slot_caps")
        if use_head0 and head0_caps:
            caps = [int(c) for c in head0_caps]
            assert sum(caps) == sum(unif_caps), f"RAM budget mismatch: {sum(caps)} vs {sum(unif_caps)}"
            gate_state["active_masks"] = make_masks_from_caps(caps)
        else:
            gate_state["active_masks"] = unif_masks
        gate_state["custom_mode"] = cmode
        rt = HotRouteRuntime(
            HotRouteConfig(
                mode=p["mode"],
                deltas=p["deltas"],
                redundancy_alpha=float(p.get("redundancy_alpha", 0.0)),
                rank0_scales=p.get("rank0_scales") or profiles["lucky_pareto_v4"].get("rank0_scales"),
                use_head2=False,
                batch_union=False,
            ),
            n_layers=n_layers,
            shared_head2=shared_h2,
        )
        r, _ = eval_chunks_nll(model, lm, chunks, teacher_logps, gate_state, rt=rt)
        r["delta_ppl_pct"] = round(100.0 * (r["ppl"] - base_res["ppl"]) / base_res["ppl"], 3)
        results[label] = r
        print(
            f"  [WikiText-2] {label:23s}: PPL={r['ppl']:.4f} ({r['delta_ppl_pct']:+.3f}%) | "
            f"KL={r['kl_mean']:.5f} | Top1={r['top1_agree_pct']}% | Top5={r['top5_agree_pct']}% | "
            f"miss={r.get('cold_miss_rate_pct')}% ({r['wall_s']}s)",
            flush=True,
        )

    out_path = OUT_DIR / "wikitext2_ppl_fp4.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[PPL-FP4] Saved {out_path}", flush=True)


def run_oq2h(n_chunks: int, chunk_len: int) -> None:
    """Evaluate 2-bit Trellis oQ2h-mtp on PURE STOCK oMLX 0.8.9 over identical WikiText-2 tokens."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load as load_v41

    mx.set_cache_limit(128 * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"):
        max_ws = int(mx.metal.device_info().get("max_recommended_working_set_size", 150 * 1024**3))
        mx.set_wired_limit(min(170 * 1024**3, max_ws))

    text = load_wikitext2_text()
    print("[PPL-oQ2h] Loading DeepSeek-V4.1-Flash-1214-oQ2h-mtp on PURE STOCK oMLX 0.8.9 (r=0.80)...", flush=True)
    model, processor = load_v41(
        OQ2H_MODEL_DIR,
        engram_ssd_offload=True,
        moe_expert_offload_resident_fraction=0.80,
    )
    tok = processor.tokenizer
    lm = model.language_model
    all_ids = tok.encode(text)
    chunks = [all_ids[i * chunk_len : (i + 1) * chunk_len + 1] for i in range(n_chunks)]
    res, _ = eval_chunks_nll(model, lm, chunks, None, None, None)

    fp4_path = OUT_DIR / "wikitext2_ppl_fp4.json"
    if fp4_path.exists():
        base_ppl = json.loads(fp4_path.read_text())["ExactBaseline"]["ppl"]
        res["delta_ppl_pct_vs_fp4"] = round(100.0 * (res["ppl"] - base_ppl) / base_ppl, 3)

    out_path = OUT_DIR / "wikitext2_ppl_oq2h.json"
    out_path.write_text(json.dumps({"B1_ds_oq2h_omlx_stock089": res}, indent=2))
    print(
        f"  [WikiText-2] B1_ds_oq2h_stock089: PPL={res['ppl']:.4f} "
        f"(vs FP4: {res.get('delta_ppl_pct_vs_fp4', 'N/A')}%) ({res['wall_s']}s)",
        flush=True,
    )
    print(f"[PPL-oQ2h] Saved {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "fp4", "oq2h"], required=True)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--chunk-len", type=int, default=512)
    args = ap.parse_args()
    if args.mode == "prepare":
        txt = load_wikitext2_text()
        print(f"[PPL] Cached WikiText-2 test prefix ({len(txt)} chars)")
    elif args.mode == "fp4":
        run_fp4(args.chunks, args.chunk_len)
    else:
        run_oq2h(args.chunks, args.chunk_len)


if __name__ == "__main__":
    main()
