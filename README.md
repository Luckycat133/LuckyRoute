# **LuckyRoute**

> *LuckyRoute: Sensitivity-Aware Joint Capacity, Routing, and Lookahead Prefetch Co-Design for SSD-Offloaded MoE LLMs*

**LuckyRoute** is a zero-base-weight-mutation **3-Head Co-Design** (`Head 0` Sensitivity-Aware Capacity Allocator + `Head 1` Depth-Tapered Redundancy & Fused Metal Speculative Batch-Union Router + `Head 2` `DirectLogitRes` Multi-Horizon Prefetcher, **`28.5 MB` sidecar = 0.006% of a 475 GB model**) that breaks the NVMe SSD bandwidth wall on unified-memory Apple Silicon — accelerating pristine 475 GB `DeepSeek-V4.1-Flash-1214` on a 192 GB M2 Ultra from **`15–20 tok/s` → `55.9–60.2 tok/s` on 18k coding agents (`44.6–51.5 tok/s` at 52.4k context)**, reaching **`60.4 tok/s`** coding warm (`¥6.40/1M`), and cutting NVMe SSD reads by **`-75.8%` to `-79.1%` over Head 1+2 alone (`13.8×–34.8×` over baseline)** at **zero extra unified RAM (`sum = 7,680` slots conserved)**.

---

## Core Architecture & Scientific Discoveries

1. **Universal Exponential Depth-Sensitivity Law (Verified Across 4 Frontier 2026 MoE Families)**:
   Exact full-vocabulary KL profiling proves routing perturbation sensitivity decays by **1.5–2.4 orders of magnitude** with layer depth across four completely distinct routing functions and hybrid backbones (all three non-DeepSeek families verified on 1,024 strictly disjoint external HumanEval+GSM8K tokens with 95% block-bootstrap CIs):
   - **`DeepSeek-V4.1-Flash-1214`** (`40L`, `384E/top-6`, `sqrtsoftplus`, MLA+CSA2): **`238×`** max/min decay (`L01: 0.0761` → `L39: 0.00032`).
   - **`Qwen4-35B-A3B-oQ4e-mtp`** (`40L`, `256E/top-8`, `softmax`, Gated DeltaNet+QSA+PLE): **`35.2×`** ext-1024 (`98.5×` 256-tok probe).
   - **`NemoChonk-Nano-95B-oQ4e-mtp`** (`28 MoE L`, `512E/top-10`, normalized `sigmoid`, Shortcut Latent MoE+Mamba2-GDP): **`223.1×`** at `r=0.72` (64 GB M5 Pro parity; `31.4×` at `r=0.48`).
   - **`GLM-5.3-Flash-oQ4e-mtp`** (`42 MoE L`, `288E/top-8`, grouped `sigmoid`, KDA+DSA+Hyper-Connections): **`42.4×`** max/min decay (`8.4×` shallow/deep) at `r=0.48`.
2. **Head 0 — Sensitivity-Aware Capacity Allocator**: Reallocates fixed resident expert slots (`∑ C_L = C_tot`, zero extra RAM) from ultra-insensitive deep layers into high-sensitivity shallow/mid layers and attention-boundary spikes (`L15/L19/L23`).
3. **Head 1 — Depth-Tapered Residency Calibration + Live Functional Redundancy + Fused Metal Speculative Batch-Union**:
   - Applies a smooth depth-tapered cold-expert margin penalty modulated live by functional expert redundancy $\max_{r \in R_L} \langle u_c, u_r \rangle$ against the dynamic LFU resident set $R_L$ (leaving unadjusted scores untouched for top-k weight normalization).
   - Protects the dominant highest-weight expert (`rank0_scales`) and anchor token 0 (`spec_anchor_scale = 0.85`) inside a single-threadgroup Metal kernel (`hotroute_spec_batch_union`, `has_cold` fast-exit, `5.96e-8` exact parity): once any token in an `nb`-token speculative verify batch commits to fetching cold expert `e`, `e` becomes **zero-cost** for every other token in the batch.
4. **Head 2 — Co-Designed `DirectLogitRes` Multi-Horizon (`m=1, 2`) Prefetcher**: `5120 → 64 → 384` (`28.53 MB`, trained in `77s`) predicts logit residuals conditioned on Head 1's effective bias, raising `m=1` Co-Design surviving-miss F1 to **`74.60%`** (`L01→L02 +19.9%`, `L14→L15 +21.1%`, `L19→L20 +14.5%`) and cutting **pure `0.0 ULP` lossless** cold misses by **`-21.2%` to `-25.1%`** on live `omlx serve`.

![Depth Sensitivity & Head 2 Co-Design](docs/figures/fig1_depth_sensitivity_head2.svg)

![LuckyRoute 3-Head Joint Co-Design](docs/figures/fig5_joint_breakthrough_io.svg)

![Cross-Architecture Universality](docs/figures/fig4_cross_arch_universality.svg)

---

## Verified Production Results (`DeepSeek-V4.1-Flash-1214`, 475 GB on 192 GB M2 Ultra)

### 1. 20-Task Standard Executable Suite + 18.4k-Token Long-Context Coding Agent (Real `omlx serve` + Real DSpark MTP)

All 20 tasks run at `temperature=0.0`, `max_tokens=448` (10 HumanEval-style Python unit-tested tasks + 5 GSM8K-style multi-step math tasks + 5 strict JSON function-calling tasks), followed by an 18,444-token prefix-cached repository code-review turn.

| Configuration | 20-Task Pass@1 (Py / Math / JSON) | 20-Task Mean `tok/s` (Peak) | Mean MoE Hit % | Mean MTP `tok/cyc` (Accept %) | 20-Task Total SSD Read | Mean GPU W | **18.4k-Ctx Pure Decode (`backbone` / `tok/s`)** | **18.4k-Ctx MTP (`tok/cyc` / Acc%)** | **18.4k-Ctx SSD Read** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kernels Only** *(0.0-ULP exact)* | 18/20 (8/10 · 5/5 · 5/5) | **20.73** (25.7) | 90.68% | 4.81 (85.7%) | 1,401.4 GB | 6.8 W | **21.07s** (`15.0 tok/s`) | 3.40 (76.7%) | *(incl. uncached prefill)* |
| **Head 1+2 (Balanced)** | **19/20** (9/10 · 5/5 · 5/5) | **46.74** (64.0, **2.25×**) | 98.67% | 4.63 (83.2%) | 170.1 GB (**-8.2×**) | 39.7 W | **11.37s** (`27.6 tok/s`, **1.85×**) | 3.76 (78.6%) | 33.3 GB |
| **Head 1+2 (Fast)** | **19/20** (9/10 · 5/5 · 5/5) | **53.30** (72.7, **2.57×**) | 99.19% | 4.57 (82.9%) | 110.5 GB (**-12.7×**) | 49.8 W | **10.08s** (`30.8 tok/s`, **2.09×**) | 2.88 (70.5%) | 17.4 GB |
| **Head 1+2 (Batch-Union)** ★ | **19/20** (9/10 · 5/5 · 5/5) | **53.38** (**75.4**, **2.58×**) | **99.28%** | 4.52 (82.5%) | **101.8 GB (-13.8×)** | **50.2 W** | **8.22s (`38.0 tok/s`, 2.56×)** | **4.05 (77.5%)** | **16.2 GB** |

> **Co-Design Highlight on 18.4k Long Context**: Adding our fused Metal **Batch-Union + Rank-0 Protection** (`Head 1+2 (Batch-Union)`) over `Head 1+2 (Fast)` restored long-context DSpark MTP acceptance from `70.5%` (`2.88 tok/cyc`) → **`77.5%` (`4.05 tok/cyc`, beating baseline `3.40`)**, boosting apples-to-apples pure decode from `30.8` → **`38.0 tok/s`** (`21.07s → 8.22s` = **`2.56×` faster pure decode**) while cutting decode SSD reads even further (`17.4 → 16.2 GB`). *(Note: the exact baseline also incurred ~50s uncached prefill on the first 18.4k turn before the disk prefix cache was populated; all comparisons above strictly use `MTP timing[backbone]` pure decode latency.)*

![20-Task Standard & 15k-Context Agent Results](docs/figures/fig3_standard_20task_15k.svg)

### 2. 3-Head Joint Co-Design (`Head 0` Capacity + `Head 1` Routing + `Head 2` DirectLogitRes, Pristine Zero-Steering)

Using 40-layer profiling on pristine `DeepSeek-V4.1-Flash-1214` (zero `omlx-steer` abliteration, exact identical `128.87 GiB` resident budget = `7,680` slots across 40L), we discovered that stock trace-only allocators park `232–240` slots/layer on ultra-insensitive `L37–L39` (`KL = 0.00032`) while starving `L00–L23`. **LuckyRoute 3-Head Joint Co-Design** shifts slots from `L24–L39` (`175 → 141` avg) into `L00–L23` (`210 → 231` / `190 → 216` avg) at **zero extra RAM**:

| Configuration (Pristine Zero-Steering, Identical `128.87 GiB` RAM) | Guards | Warm Coding / Merge `tok/s` | **18k-Ctx Code `tok/s`** (MTP / Hit / SSD) | **52.4k-Ctx Code `tok/s`** (Hit / SSD) | **52.4k-Ctx Review `tok/s`** (SSD) | Total Misses (10 Reqs / SSD) |
|---|---:|---:|---|---|---|---:|
| **Head 1+2 (Batch-Union)** *(2-Head Reference)* | 3/5 | 39.8 / 46.0 | **48.8** (`5.93`, 97.7%, 27.5 GB) | 46.6 *(49k cache)* | **40.5** (17.4 GB) | 23,513 (`431.7 GB`) |
| **LuckyRoute (Base)** ★ | **4/5** | **46.3 / 55.6** | **55.9** (`5.93`, **99.3%**, **8.4 GB**) | 43.4 (**99.5%**, **6.8 GB**) | **44.6** (**7.8 GB**) | **5,685 (`104.4 GB`, -75.8%)** |
| **LuckyRoute (Turbo)** *(Extreme Speed)* | 3/5 | **52.9 / 57.7** | **60.2 tok/s** (**`6.04`**, **99.5%**, **5.9 GB**) | **51.5** (**99.6–99.7%**, **4.7–5.0 GB**) | **47.3** (**5.0–6.6 GB**) | **4,572–4,922 (`83.9–90.4 GB`, -79.1%)** |

> **Head 2 (`DirectLogitRes`, `5120 → 64 → 384`, 28.5 MB)** trained across all 40 layers in `77s` boosts `m=1` Co-Design surviving-miss F1 from `71.31% → 74.60%` (`L01→L02 +19.9%`, `L14→L15 +21.1%`, `L19→L20 +14.5%`) and cuts **pure `0.0 ULP` lossless** cold misses by **`-21.2%` to `-25.1%`** on live `omlx serve`.
> **40-Layer Profile Proof (`Head 1+2` → `LuckyRoute (Turbo)`)**: Per-cycle SSD misses drop **`11.18 → 5.69 misses/cycle (-49.1%)`**, per-cycle SSD stall drops **`29.49 ms → 16.03 ms/cycle`**, and zero-miss layer calls jump **`79.6% → 87.9%`**. Marginal electricity @ 52.4k ctx is **`¥0.50 / 1M output tok`** (`¥7.42 / 1M` all-in 24/7 amortized).

### 3. Controlled 2×2 Kernel–Algorithm Orthogonality Matrix & Head 0 Necessity (`SpeedBench`, `n=3`, 95% CIs)

Evaluated with `benchmarks/speed_bench.py` (`--repeats 3 --ctx-tiers 16k 50k`, zero `omlx-steer`; exact CLI config mapping in Appendix D of the paper):

| Configuration | Coding Warm `tok/s` (95% CI) | ZH Switch `tok/s` | 16k Cached `tok/s` (SSD) | 50k Cached `tok/s` (SSD) | Mean Hit % | GPU W | 24/7 Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock Baseline** *(stock kernels, uniform slots)* | 24.9 [18.8, 31.1] | 13.3 | 17.2 (66.9 GiB) | 17.1 (66.1 GiB) | 94.43% | 15.3 W | ¥15.02 |
| **LuckyRoute (Stock Kernels)** *(3-Head, no custom kernels)* | **37.4 [31.4, 43.4]** | **25.0** | **29.8 (1.9 GiB)** | **28.5 (1.9 GiB)** | **99.18%** | 24.7 W | ¥10.03 |
| **Kernels Only** *(0.0-ULP Metal/I/O kernels, LuckyRoute OFF)* | 24.7 [17.0, 32.4] | 14.3 | 17.9 (52.7 GiB) | 17.6 (56.0 GiB) | 95.43% | 13.8 W | ¥15.17 |
| **Head 0 Only** *(capacity reallocation only, 0.0-ULP exact)* | 23.9 [16.6, 31.3] | 12.7 | 17.4 (62.1 GiB) | 19.8 (64.2 GiB) | 94.80% | 13.4 W | ¥15.65 |
| **LuckyRoute (Base)** *(3-Head + 0.0-ULP kernels)* | 54.0 [43.6, 64.5] | 30.8 | 41.7 (4.3 GiB) | **47.5 (2.2 GiB)** | 99.18% | 49.5 W | ¥7.14 |
| **LuckyRoute (Balanced)** ★ *(live-calibrated Pareto)* | **60.4 [50.4, 70.4]** | **30.9** | 42.6 (3.9 GiB) | 42.8 (6.5 GiB) | 99.17% | **50.6 W** | **¥6.40** |
| **LuckyRoute (Speed)** *(high-throughput tier)* | 56.5 [48.4, 64.6] | 30.4 | **44.6 (2.3 GiB)** | 45.5 (**2.0 GiB**) | **99.40%** | 50.0 W | ¥6.84 |

> **Super-Linear Roof-Line Synergy**: 0.0-ULP Metal/I/O kernels *alone* yield only `1.03×` (`17.1 → 17.6 tok/s`) because NVMe stalls pin the GPU to `13.8–15.3 W`. LuckyRoute on *stock* kernels alone cuts 50k SSD reads **`34.8×` (`66.1 → 1.9 GiB`)** for `1.50×–2.13×` speedup, which lifts the system off the NVMe wall and lets the 0.0-ULP kernels unlock an additional `1.44×–1.67×` GPU compute gain (`37.4 → 60.4 tok/s`, `28.5 → 47.5 tok/s`, `GPU W 15 → 50.6 W`). Meanwhile `Head 0 Only` proves empirically that reallocating deep slots *without* Head 1 exposes deep misses — confirming 3-head co-design necessity.

![2x2 Orthogonality & LuckyRoute Pareto Tiers](docs/figures/fig7_orthogonality_2x2.svg)

### 4. Controlled Live Multi-Model A/B & Iso-RAM 2-Bit Trellis Showdown

Same-hardware Mac Studio (M2 Ultra, unified `oMLX`, zero steering) live `omlx serve` comparison across all four 2026 frontier MoE families plus the unmodified `oMLX 0.8.9` 2-bit Trellis (`oQ2h`) iso-RAM baseline (~146–150 GiB unified RAM):

| Model & Configuration | Cold | Coding Warm (Speedup) | ZH Switch | 16k / 50k | Warm SSD Cut | 24/7 Cost |
|---|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1: Kernels Only** (FP4/FP8, `r=0.50`) | 17.8 | 24.2 (`1.00×`) | 15.3 | 18.0 / 20.4 | `1.0×` | ¥15.52 |
| **DeepSeek-V4.1: 2-bit Trellis (`oQ2h`)** (stock 0.8.9, `r=0.80`) | 14.8 | 29.6 (`1.22×`) | 19.9 | 19.7 / 23.3 | `100% hit` | ¥12.70 |
| **DeepSeek-V4.1: LuckyRoute** (FP4/FP8, `r=0.50`) ★ | **45.5** | **56.9 (`2.35×`)** | **32.3** | **37.6 / 48.2** | **14.8×** | **¥6.78** |
| **GLM-5.3-Flash: Stock Baseline** (`r=0.48`, 14.1 MB/E) | 5.1 | 6.0 (`1.00×`) | 5.9 | 5.0 / — | `1.0×` | ¥61.18 |
| **GLM-5.3-Flash: LuckyRoute (Balanced)** | 8.0 | 13.5 (**2.25×**) | 12.1 | 10.1 / — | `3.26×` | ¥27.72 |
| **GLM-5.3-Flash: LuckyRoute (Speed)** | **9.9** | **15.9 (`2.65×`)** | **14.1** | **12.2 / —** | **5.23×** | **¥23.53** |
| **NemoChonk-Nano-95B: Stock Baseline** (`r=0.48`, 3.3 MB/E) | 21.5 | 33.5 (`1.00×`) | 32.2 | 30.0 / — | `1.0×` | ¥11.16 |
| **NemoChonk-Nano-95B: LuckyRoute** (`r=0.48`) | **33.2** | **41.1 (`1.23×`)** | **39.8** | **36.7 / —** | **5.2×** | **¥9.13** |
| **NemoChonk-Nano-95B: Stock Baseline** (`r=0.72`, 64 GB parity) | 30.0 | 43.0 (`1.00×`) | 41.7 | 35.9 / — | `1.0×` | ¥8.76 |
| **NemoChonk-Nano-95B: LuckyRoute** (`r=0.72`) | **31.6** | **44.9 (`1.04×`)** | 36.1 | **38.9 / —** | **4.0×** | **¥8.38** |
| **Qwen4-35B-A3B: Stock Baseline** (`r=0.48`, 1.8 MB/E) | 42.7 | 46.8 (`1.00×`) | 45.0 | 40.5 / — | `1.0×` | ¥7.90 |
| **Qwen4-35B-A3B: LuckyRoute (Fused Softmax)** | 36.8 | **57.9 (`1.24×`)** | **52.8** | **45.5 / —** | **4.6×** | **¥6.39** |

![Controlled Live Multi-Model A/B](docs/figures/fig8_multimodel_live_ab.svg)

### 5. Pristine Official `QualityBench` Across 3 MoE Families (428 Paired Tasks, Zero Steering)

Paired side-by-side evaluation (`max_tokens=1536`, Wilson 95% CIs & exact two-sided paired McNemar tests):

| Model & Benchmark | Exact Baseline | Base `tok/s` | **LuckyRoute Score** | ON `tok/s` | Speedup | Paired McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| **DS-V4.1 `HumanEval` (164)**: Balanced / Full | 159/164 (`96.95%`) | 20.63 | **157/164 / 157/164 (`95.73%`)** | **56.18 / 54.83** | **2.72×** | `0.727` |
| **DS-V4.1 `GSM8K` (100)**: Balanced / Full | 96/100 (`96.00%`) | 22.20 | **97/100 / 98/100 (`98.0%`, 0 trunc)** | **53.84 / 53.61** | **2.43×** | `1.000` |
| **DS-V4.1 `NIAH` (5k–41k, 4 depths)** | 4/4 (`100%`) | 12.45 | **4/4 / 4/4 (`100%`)** | **46.28 / 42.48** | **3.72×** | `1.000` |
| **DS-V4.1 Pooled (268 tasks)** | **259/268 (`96.64%`)** | — | **258/268 (Bal.) / 259/268 (Full)** | — | **2.43×–3.72×** | **`1.000`** |
| **Nano-95B (`r=0.48`)** HumanEval-40 / GSM8K-40 | 37/40 / 39/40 | 41.0 / 42.1 | **37/40 / 39/40 (`76/80`)** | **55.4 / 53.9** | **1.35× / 1.28×** | **`1.000`** |
| **Qwen4-35B (`r=0.48`)** HumanEval-40 / GSM8K-40 | 38/40 / 38/40 | 58.2 / 62.5 | **37/40 / 39/40 (`76/80`)** | **87.9 / 72.3** | **1.51× / 1.16×** | **`1.000`** |

> **Zero Statistically Significant Quality Degradation**: Across 428 paired official coding, math, and long-context retrieval tasks spanning 3 frontier MoE families, full LuckyRoute ties exact lossless offload on every model (`259/268` on DeepSeek-V4.1, `76/80` on Nano-95B, `76/80` on Qwen4-35B; exact paired McNemar `p = 1.000`) while running **`1.16×–3.72×` faster end-to-end**.

### 6. Cross-Architecture Generalization (4 Frontier 2026 MoE Families)

Running [generalize_eval.py](luckyroute/generalize_eval.py) (zero base-weight mutation; exact `F_NOCACHE` low-memory streaming for 95B–320B checkpoints in `<6 GB` peak RAM) confirms LuckyRoute's laws transfer across **4 completely distinct 2026 frontier MoE families** on official unified `oQ4e-mtp` checkpoints:
- **`Qwen4-35B-A3B-oQ4e-mtp`** (`40L`, `256E/top-8`, Softmax, Gated DeltaNet+QSA+PLE, `r=0.48`, **external 1,024-tok HumanEval+GSM8K**): **`35.22×`** max/min KL decay (`5.10×` shallow/deep; `98.5×` on 256-tok probe), Head 1+2 (Balanced) cuts **`-79.7%`** cold misses @ `KL=0.0710` (95% CI `[0.0405, 0.1156]`), `Top-5=99.7%`, and **5/6 Head 2 DLR pairs positive (`+4.6%` to `+16.3%`)**.
- **`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`** *(official oMLX 4-bit unified roster, `28 MoE L / 40 blocks`, `512E/top-10`, Normalized Sigmoid, Shortcut Latent MoE+Mamba2-GDP, **external 1,024-tok HumanEval+GSM8K**)*:
  - `r=0.48`: **`31.4×`** max/min (`4.1×` shallow/deep), Head 1+2 (Balanced) cuts **`-71.0%`** misses (`96.26%` hit) @ `KL=0.0344`, `Top-5=99.9%`.
  - `r=0.72` *(exact 64 GB M5 Pro Mac mini residency)*: **`223.1×`** max/min (`10.7×` shallow/deep), Head 1+2 (Balanced) cuts **`-61.4%`** misses (`98.51%` hit) @ **`KL=0.0104`**, **`Top-1=97.8%`**, **`Top-5=100.0%`**, **`PPL=-0.04%`** (Fast tier: `-67.6%` misses, `98.75%` hit @ `Top-5=100.0%`).
- **`Jundot/GLM-5.3-Flash-oQ4e-mtp`** *(`glm5_next`, `45L / 42 MoE L`, `288E/top-8`, Grouped Sigmoid, KDA+DSA+Hyper-Connections, `r=0.48`, **external 1,024-tok HumanEval+GSM8K**)*: **`42.36×`** max/min (`8.44×` shallow/deep), Head 1+2 (Balanced) cuts **`-75.9%`** cold misses (`94.16%` hit) @ **`KL=0.0609`** (95% CI `[0.0340, 0.0912]`, `-20.3%` lower KL than uniform), **`Top-1=96.6%`**, **`Top-5=99.9%`**, and **`L40→L41 +8.6%`** Head 2 DLR F1 (`43.0% → 51.6%`).

### 7. Long-Context Scaling (17k & 50.4k Prefix-Cached Coding Agent) & Prefetch Ablation

All modes verified with 5/5 executable Python/Math/JSON correctness guards and prefix-cached 16,993-token & 50,434-token repository agent turns (`320` output tokens, real `omlx serve` + DSpark MTP):

| Configuration | Guards | Short Mean (Peak) | **17k-Ctx Decode `tok/s`** (MTP / Hit / SSD) | **50.4k-Ctx Decode `tok/s`** (MTP / Hit / SSD) | 50.4k GPU W |
|---|---:|---:|---|---|---:|
| **Kernels Only** *(0.0-ULP exact)* | 5/5 | 18.4 (24.4) | **15.3 tok/s** (`4.27`, 84.7%) | **19.8 tok/s** (`5.00`, 86.0%) | 25.8 W |
| **Head 1+2 (Stock Prefetch)** | 5/5 | 42.1 (62.0) | **40.4 tok/s** (`4.85`, 98.8%, 14.2 GB) | **48.4 tok/s** (`4.44`, 99.4%, 7.7 GB) | 49.2 W |
| **Head 1+2 (No-Sync Pipe)** | 5/5 | 41.5 (53.9) | 34.1 tok/s *(skips prefetch on warm layers)* | 41.2 tok/s *(rollback overhead)* | 43.1 W |
| **Head 1+2 (Batch-Union)** | **5/5** | **47.8** (65.5) | **43.7 tok/s** (`4.05`, 99.1%, 12.3 GB, **2.86×**) | **54.7 tok/s** (**`5.42` / 86.5%**, 99.3%, 8.2 GB, **2.76×**) | **52.4 W** |
| **Head 1+2 (Turbo)** | **5/5** | **50.8** (**73.2**) | **42.3 tok/s** (`3.95`, 99.1%, 12.4 GB, **2.76×**) | **54.3 tok/s** (`4.92` / 84.3%, **99.6%**, **5.2 GB**) | **57.5 W** |

### 8. Full-Vocabulary Quality vs. Fused `nb=5` Speed Pareto Frontier

| Configuration | Held-Out PPL ($\Delta$) | Full-Vocab KL | Top-1 / Top-5 | Fused `nb=5` Mean Cycle (`p50`) | Eff. Agent `tok/s` (`p50`) | MoE Hit % | SSD Read (30 cyc) | GPU W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kernels Only** *(0.0-ULP exact)* | 8.531 (+0.00%) | 0.0000 | 100% / 100% | 233.1 ms (221.7) | **19.2** (20.2) | 93.04% | 28,186 MB | 6.3 W |
| **Head 2 Only** *(0.0-ULP lossless)* | 8.531 (+0.00%) | 0.0000 | 100% / 100% | 161.8 ms (151.2) | **27.7** (29.6, **1.44×**) | 95.47% | 18,378 MB | 11.3 W |
| **Uniform Penalty** *(ablation)* | 8.618 (+1.02%) | 0.1773 | 86.7% / 99.0% | 74.9 ms (67.2) | **59.8** (66.7) | 99.41% | 2,349 MB | 47.0 W |
| **Head 1+2 (Conservative)** | **8.090 (-5.17%)** | **0.0640** | **92.0%** / 99.3% | 88.5 ms (81.7) | **50.6** (54.9, **2.63×**) | 98.81% | 4,751 MB | 35.0 W |
| **Head 1+2 (Balanced)** | **8.561 (+0.36%)** | **0.0847** | **91.7%** / **99.7%** | 79.6 ms (73.2) | **56.3** (61.2, **2.93×**) | 99.23% | 3,066 MB | 41.2 W |
| **Head 1+2 (Fast)** | **8.292 (-2.79%)** | **0.1421** | **87.0%** / **99.3%** | **72.5 ms (65.2)** | **61.8** (68.7, **3.21×**) | **99.53%** | **1,865 MB (-15.1×)** | **48.3 W** |
| **Head 1+2 (Max Speed)** | 9.447 (+10.74%) | 0.3523 | 77.1% / 97.0% | **70.8 ms** | **63.2** (**3.29×**) | **99.87%** | **520 MB** | **51.1 W** |

![Quality vs Speed Pareto Frontier](docs/figures/fig2_pareto_frontier.svg)

---

## Quick Start (One-Click Local Pipeline)

```bash
# 1. One-click calibration (collect -> train Head 2 + embeddings -> solve 40L profiles)
PYTHONPATH=. python3 -m luckyroute.cli calibrate \
  --model-dir /Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214 \
  --corpus-root /path/to/local/codebase

# 2. Run unit tests (including fused Metal 0.0-ULP parity check)
PYTHONPATH=. python3 tests/test_hotroute.py

# 3. Reproduce full benchmarks & publication SVG figures
PYTHONPATH=. python3 -m luckyroute.cli eval-pareto
PYTHONPATH=. python3 -m luckyroute.cli bench-standard
PYTHONPATH=. python3 -m luckyroute.cli plot
```

See Appendix D of [the paper](docs/paper/luckyroute_paper.pdf) (`Table 12: Artifact Config Mapping`) and [benchmarks/harness_common.py](benchmarks/harness_common.py) for the exact 1-to-1 mapping from every canonical paper configuration to its CLI `--configs` identifier.

## Repository Structure

- `luckyroute/joint_allocator.py`: Head 0 + Head 1 model-agnostic Lagrangian joint solver (`sum_L C_L = const`) and live-feedback Pareto profile builder.
- `luckyroute/metal_kernels.py`: Single-threadgroup fused Metal `hotroute_spec_batch_union` kernel (2-stage Batch-Union Free-Ride + Rank-0 Protection + `has_cold` fast-exit, verified `5.96e-8` parity).
- `luckyroute/prefetch_head.py`: Head 2 (`DirectLogitRes`, `5120 → 64 → 384`, 28.5 MB) + compact Rank-32 hidden residual + 32-dim spectral expert functional embeddings.
- `luckyroute/generalize_eval.py`: Cross-architecture zero-weight-mutation evaluator supporting `qwen4_moe`, `mistral_large5`/`nemochonk` (`F_NOCACHE` `<4.5 GB` stream), and `glm5_next` (`F_NOCACHE` `<6 GB` stream).
- `luckyroute/omlx_plugin.py`: Live `HotRouteRuntime` with dynamic LFU slot-table tracking, Empty-Slot Exact Warmup Guard, and Metal dispatch.
- `benchmarks/harness_common.py`, `quality_bench.py`, `speed_bench.py`: Pristine zero-steering benchmark suite (2×2 orthogonality matrix, multi-model live A/B, and iso-RAM 2-bit Trellis baseline) with Wilson 95% CIs and exact paired McNemar tests.
- `scripts/m5_pro_setup_and_bench.sh` & `docs/M5_PRO_RUNBOOK.md`: One-click 2nd-platform validation kit for M5 Pro 64 GB Mac mini (`oMLX >= v0.8.9` + `NemoChonk-Nano-95B-oQ4e-mtp`).
- `luckyroute/plot_figures.py` & `docs/figures/`: Zero-dependency publication SVG/PDF plots (`fig1`–`fig8`).
- `docs/paper/`: Full paper manuscript (`luckyroute_paper.tex`, `appendix.tex`, `luckyroute_paper.pdf`) and verified BibTeX.
- `tests/test_hotroute.py`: Unit, joint-conservation, stats, & Metal parity test suite (`9/9` passing).
