# REVIEWER #2 — MLSys / NeurIPS Reproducibility Audit
**Project:** LuckyRoute (`moe-hotroute`)  
**Repo:** `/Users/Shared/projects/moe-hotroute`  
**Date:** 2026-12-24  
**Scope (read in full):** `docs/EXPERIMENT_MASTER_PLAN.md`, `docs/QUANTIZATION_SELECTION_TABLE.md`, `benchmarks/harness_common.py`, `benchmarks/quality_bench.py`, `benchmarks/speed_bench.py`, `moe_hotroute/joint_allocator.py`, `moe_hotroute/omlx_plugin.py`, `benchmarks/results/joint_breakthrough_report.json`, `artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json`, `artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json`, `moe_hotroute/generalize_eval.py`  
**Verdict:** The system shows real engineering, but the *claims* outrun the *measurements*. As written, the paper will not survive review: truncated reasoning outputs, a 256-token generalization eval, an asserted-but-never-fit convex KL surrogate, no statistical confidence intervals anywhere, a promised S0 orthogonality control that was never run, and a joint-allocator optimized against its own E8 trace. All fixable before the expensive GPU sweep — but they must be fixed, not hand-waved.

---

## Executive Summary

**6 objections, ranked fatal → major.** (1) Reasoning-quality numbers are measured on outputs hard-capped at `max_tokens=420/512/768` (`quality_bench.py:179,201,226`; `EXPERIMENT_MASTER_PLAN.md:30` "3/5–4/5 @ max_tokens=420") — the joint report shows `output_tok: 420` repeated exactly across `math_mod` in every experiment, i.e. the cap binds and Pass@1 is measured on truncated generations. (2) Generalization claims rest on `n_eval_tokens=256` (`generalize_eval.py:1118`; `gen_*_r072.json:5`) drawn partly from the project's own `moe_hotroute/*.py` sources (`generalize_eval.py:377-383`) — self-referential, underpowered, no CIs. (3) Zero statistical machinery anywhere: no `sem`/`std`/CI/paired-test in `benchmarks/*.py` or `moe_hotroute/*.py`; every "2.58×"/"6.3×" speedup and KL figure is a single-run point estimate. (4) The Head 0+1 "convex KL surrogate" is asserted (`joint_allocator.py:126` "strictly CONVEX") but calibrated at exactly one point (`cap=192, delta=0.35`, line 133) with hardcoded `kl_power=1.65` (line 117) and never fit to data. (5) The promised S0 stock-oMLX vs R10 orthogonality check (`EXPERIMENT_MASTER_PLAN.md:100`) does not exist in `joint_breakthrough_report.json` (keys: E8, E10, E11, E12 only) and no S0 config exists in `harness_common.py` — so "5.5×–6.3× vs S0" (`EXPERIMENT_MASTER_PLAN.md:98`) is unmeasured. (6) `joint_allocator.py` hardcodes `LIVE_E8_MISSES` (lines 41-45) — the optimizer is fit to E8's own observed trace, then claims improvement vs E8: circular self-fulfillment.

**Before any expensive GPU sweep:** re-run quality benchmarks without truncation caps and with full HumanEval/GSM8K; add ≥3 repeated runs with 95% CIs and paired significance vs E0_stock; flush or reset the prefix cache between speed tiers and stop treating prime turns as "uncounted"; add the S0 stock-oMLX baseline and Head-0/Head-1/Head-2 single-head ablations; remove hardcoded E8 traces and fit/verify the convex KL claim; generalize_eval needs ≥2k held-out tokens, an external (non-repo) corpus, and paired bootstrap. Tighten the manuscript: drop "production default" and "5.5×–6.3× vs S0" until S0 is measured; qualify Head 2 F1 gains (most pairs = 0.0 in both generalization JSONs) as layer-pair-specific, not universal; qualify "zero extra RAM" because `joint_allocator.py` repairs the budget with a post-hoc `±1` greedy (lines 207-219), not an exact constraint; qualify all 256-token KL/decay-ratio numbers as underpowered.

---

## 1. Top 6 Fatal / Major Reviewer #2 Objections

### Objection 1 — Fatal: Reasoning quality measured on truncated outputs (invalid Pass@1)
**Evidence.** `quality_bench.py:179` HumanEval `max_tokens=768`; `quality_bench.py:201` GSM8K `max_tokens=512`; `quality_bench.py:226` NIAH `max_tokens=64`. `EXPERIMENT_MASTER_PLAN.md:30` explicitly describes the current quality gate as "3/5–4/5 @ max_tokens=420". `joint_breakthrough_report.json` shows `output_tok: 420` exactly repeated for `math_mod` across E8 (line 104), E10 (line 341), E11 (line 552), E12 (line 844) — a hard cap binding on every math trial. GSM8K "step by step" answers and code completions are cut mid-generation; correctness is therefore unmeasurable.
**Consequence:** Every quality claim ("19/20", "4/5 guards", Head 1 quality parity) rests on truncated generations. A reviewer can reject the entire quality section on this alone.
**Fix:** raise caps so `completion_tokens < 0.9 × max_tokens` (assert it), or generate until EOS with a large ceiling (≥2048 for GSM8K, ≥4096 for HumanEval).

### Objection 2 — Major: Generalization eval is a 256-token, partially self-referential micro-test
**Evidence.** `generalize_eval.py:1118` default `n_eval_tokens=256`; `gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json:5` records `n_eval_tokens: 256`; `n_calib_tokens: 2048`. `generalize_eval.py:377-383` builds `eval_text` from `REPO_ROOT.glob("moe_hotroute/*.py")` — the project's own source files, including code the method was tuned on. The Qwen4 JSON likewise runs only 4 corpus texts (`elapsed_sec: 80.0`).
**Consequence:** Depth-sensitivity decay ratios (`238×`, `98.47×`, `108.86×`) and KL curves are estimated on 256 held-out tokens — standard error is large, no confidence interval is reported, and part of the eval text overlaps the codebase under study.
**Fix:** `n_eval_tokens ≥ 2048` held-out, external corpus (not `moe_hotroute/*.py`), report mean ± 95% CI over token/bootstrap blocks.

### Objection 3 — Fatal: No statistical confidence intervals or paired significance anywhere
**Evidence.** Verified absence: `benchmarks/quality_bench.py`, `benchmarks/speed_bench.py`, `benchmarks/harness_common.py`, `moe_hotroute/joint_allocator.py`, `moe_hotroute/omlx_plugin.py`, `moe_hotroute/generalize_eval.py` contain no `sem`, `std`, `ci`, `ttest`, `wilcoxon`, `bootstrap`, or `scipy.stats` usage. `joint_breakthrough_report.json` records one timestamp per experiment (`"timestamp": "2026-12-24 18:19:38"`, etc.) — single runs. `speed_bench.py` reports `mean_tps` across only 2 coding prompts (`coding_warm_1`, `coding_warm_2`, line 221-222) with no variance.
**Consequence:** "2.58×", "6.3×", "-79.1% misses" are point estimates; a reviewer cannot tell if deltas exceed run-to-run variance. NeurIPS/MLSys requires paired significance vs the matched baseline.
**Fix:** ≥3 repeats per config, report mean ± 95% CI (bootstrapped), paired Wilcoxon/ttest vs `E0_stock`, and require `p < 0.05` before claiming any speedup/quality delta.

### Objection 4 — Major: Head 0+1 "convex KL surrogate" asserted, never fit
**Evidence.** `joint_allocator.py:126` comment: "Real full-vocab KL is strictly CONVEX in substitution fraction (~sub^1.65)". `line 143`: `est_kl = kl_d035[lid] * ((sub / s_ref) ** kl_power)` with hardcoded `kl_power=1.65` (`line 117`). Calibration point is exactly one: `eval_layer_point(..., 192, 0.35, 1.0)` at `line 133`, stored as `ref_sub_035` (`line 131-134`). No sweep over substitution fraction, no R² fit, no residual check. `lines 224-228` then report `est_total_kl` (modeled, never measured) as if it were an empirical KL, including `kl_change_vs_e8_pct`.
**Consequence:** The central theoretical contribution (KL reduction at fixed RAM) is a modeled quantity resting on an unverified convexity assumption calibrated at a single operating point.
**Fix:** sweep `sub ∈ [0,1]` per layer, fit `kl ~ a·sub^p`, report fitted `p` and R²; headline KL numbers must come from `generalize_eval.py`'s measured full-vocab KL (`_kl_and_agree`), not `est_kl`.

### Objection 5 — Major: Promised S0 stock-oMLX vs R10 orthogonality control was never run
**Evidence.** `EXPERIMENT_MASTER_PLAN.md:100`: "one `S0 + LuckyRoute` toggle check ... to prove `LuckyRoute` delivers its full algorithmic speedup independently of R10 kernels." `EXPERIMENT_MASTER_PLAN.md:94` defines S0 as "Stock upstream oMLX 0.8.6 ... 9.6 tok/s". But `joint_breakthrough_report.json` contains **no S0 entry** — results keys are E8, E10, E11, E12 only. `harness_common.py` `EXPERIMENTS` registry (`lines 77-195`) has no S0 stock-oMLX config; `E0_stock` is already R10 lossless (`lines 78-86`). Current environment is `oMLX >= v0.8.8` (`EXPERIMENT_MASTER_PLAN.md:47`), not pinned 0.8.6.
**Consequence:** "5.5×–6.3× vs S0" (`EXPERIMENT_MASTER_PLAN.md:98`) and the engine-vs-algorithm increment breakdown (Tier 2 waterfall, `lines 94-98`) are unverified; the speedup could be entirely attributable to R10 engine kernels rather than LuckyRoute.
**Fix:** add S0 stock-oMLX 0.8.6 to the registry, run S0 and S0+LuckyRoute, report the orthogonal algorithmic increment separately from the R10 engine increment.

### Objection 6 — Major: Head 0 allocator fit to its own E8 trace (circular), plus Head 2 gains are cherry-picked
**Evidence.** `joint_allocator.py:41-45`: `LIVE_E8_MISSES` = "Real live misses observed under E8_hr_fast_bu_rp ... (517 verify cycles)" is baked into the optimizer as ground truth. The solver then minimizes `est_kl + lam_miss * misses` against that E8-derived table and reports `miss_reduction_vs_e8_pct` (`line 222`) — improvement measured against the very trace that defined the loss. Separately, Head 2 gains: `gen_Qwen4-35B-A3B-oQ4e-mtp.json` `head2_dlr_m1` shows `gain_f1: 0.0` for 5 of 6 pairs (`lines 325, 331, 339, 347, 353`), only L0→L1 `0.016` (`line 318`); `gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json` shows `gain_f1: 0.0` for L0→1, L1→2, L2→3, L7→8 (`lines 278, 289, 300, 312`), with gains only at L14→L15 (`+0.0968`, line 323) and L26→L27 (`+0.0498`, line 333). `EXPERIMENT_MASTER_PLAN.md:36` quotes "+9.56% F1 on hard L14→L15" and "+5.0% (L26→L27)" — cherry-picked layer pairs, no significance, most pairs zero.
**Consequence:** The Head 0 "improvement vs E8" is self-fulfilling; the Head 2 "DirectLogitRes helps" claim is true for 2 of ~11 measured layer-pairs and zero for the rest.

---

## 2. Exact Code-Level & Experimental Hygiene Fixes (before GPU sweep)

### `benchmarks/quality_bench.py`
- Remove the truncation bind: change `max_tokens=512` (GSM8K, line 201) → ≥2048; `max_tokens=768` (HumanEval, line 179) → ≥4096; `max_tokens=64` (NIAH, line 226) → ≥256. Add assert `completion_tokens < 0.9 * max_tokens`, else fail the trial (cap must never bind).
- Defaults to full benchmarks: `--humaneval-limit` default 164 (all), `--gsm8k-limit` default 1319 (all); NIAH add depths 8k/16k/32k/64k with multiple needle positions (currently single depth at 55%, line 120).
- Add `n_repeats ≥ 3` per config with mean ± 95% CI; paired Wilcoxon vs `E0_stock`; require 5/5 guards before any "production default" claim.
- Replace single `max_tokens=8` "OK" warmup (line 167) with a discard-first-N policy; compute tps from controlled measurement, not ad-hoc server-log parsing (lines 180-182).

### `benchmarks/speed_bench.py`
- Cache hygiene: flush oMLX prefix cache (or restart the server) between ctx tiers `16k→50k→96k` (line 180); do **not** treat prime turns as "uncounted" (line 186 comment) — measure prime cost separately and report cached + cold pairs.
- Single tps source: drop the client-computed fallback `completion_tokens / wall_s` (lines 165-166); use `server_tps` consistently, else the metric is not comparable across tiers.
- Add `n_repeats ≥ 3` with CI; add S0 stock-oMLX config (see Objection 5); add cold-cache baseline per tier.
- `build_repo_context` (line 49) reads repo files including the paper drafts — fine for a cache test, but document that ctx tiers are synthetic repo-context, not a standard benchmark.

### `benchmarks/harness_common.py`
- Paths hardcoded to `/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/...` (lines 215-216) and `/Users/jack/...` (lines 30-34): non-portable, breaks on any other machine. Resolve via `importlib`/`sysconfig` or env var; record exact oMLX version in manifest.
- Manifest lacks random seeds (numpy/mlx/python) — add seed capture for reproducibility; record `OMLX_*` env flags actually active (currently `extra_env` is recorded but not asserted applied).
- Add warmup-discard and a strict `server_tps`-only contract used by both bench scripts.

### `moe_hotroute/joint_allocator.py`
- **Remove** hardcoded `LIVE_E8_MISSES` (lines 41-45). Compute misses inside `eval_layer_point` from measured traces per `(cap, delta)`, or label the table explicitly as an E8-specific surrogate and do not claim `miss_reduction_vs_e8_pct` as empirical.
- **Verify convexity:** sweep substitution fraction per layer, fit `kl ~ sub^p`, report fitted exponent and R²; delete the unsupported "strictly CONVEX" assertion (line 126) unless fit confirms it.
- **Exact budget:** replace the post-hoc `±1` greedy repair (lines 207-219) with a constrained solver (knapsack/DP or QP) so `∑ C_L == total_slots` holds by construction.
- Headline KL must be *measured* (via `generalize_eval.py` `_kl_and_agree`), not `est_total_kl` (lines 224-228 report modeled values as results).

### `moe_hotroute/omlx_plugin.py`
- `rank0_scales` / `redundancy_alpha` default to `None` → rank-0 protection and redundancy modulation silently off (`lines 44-45, 158`). Make defaults explicit, log the effective per-layer `delta` and `cap` actually applied per request, and record them in the benchmark manifest.
- `cold_penalty_vec` caches by `cache_ver = misses` (line 158) — if `misses` resets mid-run the cache goes stale; invalidate on slot-table change, not miss count.

### `moe_hotroute/generalize_eval.py`
- `n_eval_tokens` default 256 → ≥2048 held-out; report CI over chunks.
- Eval corpus must not include `moe_hotroute/*.py` (lines 377-383) — self-referential leakage; use an external held-out corpus.
- Add paired bootstrap/Wilcoxon between pareto modes (`uniform_mid` vs `taper_*`) on `miss_rate` and `kl`.
- `head2_dlr_m1` reports per-pair F1; require gain significance across ≥5 layer pairs before claiming "DirectLogitRes improves lookahead".

---

## 3. Claims That Must Be Tightened / Qualified in the Paper

| Claim (source) | Problem | Required qualification |
|---|---|---|
| "5.5×–6.3× vs S0" (`EXPERIMENT_MASTER_PLAN.md:98`) | S0 never measured; no S0 row in `joint_breakthrough_report.json` | Remove, or measure S0 + S0+LuckyRoute and report algorithmic increment alone |
| "2.58×" / "2.56×" speedup (`EXPERIMENT_MASTER_PLAN.md:25`) | 5-prompt quick guards @ `max_tokens=420` (line 30); truncated outputs | Re-run full QualityBench without truncation; report CI |
| "Production Default ★" E10 (`EXPERIMENT_MASTER_PLAN.md:28`) | E10 guards = 4/5; `math_mod` truncated at exactly 420 in every experiment (`joint_breakthrough_report.json` lines 341, ...) | Drop "production"; report guard pass rate with CI and truncated-output audit |
| Head 0 "zero extra RAM, exact ∑C_L=const" (`joint_allocator.py` theorem, line 15; `caps_050` in `omlx_plugin.py:51`) | Code repairs budget via post-hoc `±1` greedy (lines 207-219), not exact constraint | Qualify as "≈ fixed budget, repaired to exact sum post-hoc" |
| "+9.56% F1 L14→L15 / +5.0% L26→L27" (`EXPERIMENT_MASTER_PLAN.md:36`) | Cherry-picked; most pairs gain 0.0 (gen Qwen4 lines 325-353; gen Mistral lines 278-333) | Report all layer pairs, mean gain, significance; head 2 = layer-pair-specific |
| "98.6% RAM hit @ KL=0.0037" (`EXPERIMENT_MASTER_PLAN.md:36`) | `n_eval_tokens=256`; underpowered | Qualify as "256-token probe, CI TBD" |
| "Depth-decay law 238× / 98.47× / 108.86×" (plan.md lines 32-36; gen JSONs) | Estimated on ≤256 eval tokens, partial repo-corpus leakage | Add CI; re-run on external held-out corpus ≥2k tokens |
| Tier 2 engine-vs-algorithm waterfall (`EXPERIMENT_MASTER_PLAN.md:94-98`) | S0 (oMLX 0.8.6) never run; current env is ≥0.8.8 | Run S0; report engine increment and algorithmic increment separately |
| "100% uniform 4-bit, 0 overrides" (QUANTIZATION_SELECTION_TABLE.md:10-13) | Metadata audit claim; not re-verified in code | Add automated gate in CI that fails on per-layer bit drift / quantized gates |

---

## 4. Missing Baselines & Ablations Reviewers Will Demand

1. **S0 stock oMLX (0.8.6) + S0+LuckyRoute** — the promised orthogonality control (`EXPERIMENT_MASTER_PLAN.md:100`), absent from `harness_common.py` registry and `joint_breakthrough_report.json`.
2. **Single-head ablations** — Head 0 alone, Head 1 alone, Head 2 alone vs. joint. Registry has E1-E9 (`harness_common.py:87-178`) but the report contains only E8/E10/E11/E12; gains cannot be attributed to Head 0 capacity reallocation specifically.
3. **Full HumanEval 164 + GSM8K 1,319** — not 5 quick guards or GSM8K-limit=200 (`quality_bench.py:251`).
4. **Tier-1 within-model paired A/B on Qwen4-35B, Mistral-5-Nano, GLM-5.3** — registry is DeepSeek-only (`harness_common.py:77-195`, every `model_id` is DeepSeek-V4.1-Flash-1214); cross-model generalization claims (`generalize_eval.py`) are not throughput claims.
5. **1-bit B1 (`UD-IQ1_M`) vs 4-bit LuckyRoute quality** — `B1_ds_1bit_gguf` exists in the registry (`harness_common.py:187-194`) but has no quality number anywhere in the report.
6. **Statistical baselines** — paired t-test/Wilcoxon vs `E0_stock`, 95% CIs on `tok/s`, miss rate, KL; none exist in code.
7. **Cold-cache vs cached pairs per ctx tier** — currently only "cached" with "uncounted" prime turns (`speed_bench.py:186-189`).
8. **oMLX version pin** — results must be reproducible at a pinned oMLX version (currently 0.8.6 claimed for S0, ≥0.8.8 in use); harness records fingerprints but never pins or reports the version.

---

**Bottom line:** The engineering (fingerprinted manifests, zero-steering server, tiered speed suite, cross-architecture generalization harness) is serious. The *evidence* as it stands supports at most: "LuckyRoute reduces SSD misses vs an E8 trace it was fit to, on truncated 5-prompt quality guards, with no statistical controls, on one machine, one model, one oMLX version." Fix items in Section 2, then re-run; the paper's headline numbers will likely shrink but become defensible.

**Signed,** Reviewer #2 (MLSys / NeurIPS reproducibility)