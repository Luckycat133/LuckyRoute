# LuckyRoute

Sensitivity-aware capacity allocation, Metal batch-union routing, and cross-layer prefetching for SSD-offloaded Mixture-of-Experts (MoE) inference on Apple Silicon (`MLX` / `oMLX`).

Running a 400B+ MoE model such as `DeepSeek-V4.1-Flash-1214` (475 GB on disk) on a 192 GB unified-memory Mac requires offloading cold experts to NVMe SSD. Under multi-token speculative decoding (MTP, `nb = 5..8` tokens per verify step), the union of routed experts across draft tokens fans out to dozens of cold experts per layer. That triggers 1.5–1.9 GB of NVMe reads per verify cycle (`~190 ms` I/O latency vs. a `~60 ms` GPU compute window), leaving the M2 Ultra GPU idling below 10 W at 15–20 tok/s.

LuckyRoute sits alongside `oMLX` without modifying base checkpoint weights (`0.0-ULP` bit-exact when disabled) and without allocating extra unified RAM (`sum = 7,680` resident expert slots = `128.87 GiB` held constant on DeepSeek-V4.1). Its learned state is a `28.53 MB` prefetch sidecar (`0.006%` of a 475 GB checkpoint), and it also supports a zero-calibration online mode out of the box.

On a 192 GB M2 Ultra running unmodified `DeepSeek-V4.1-Flash-1214`:
- **20-task executable suite**: `20.73 -> 53.38 tok/s` (`2.58x`), SSD reads reduced `13.8x` (`1,401.4 -> 101.8 GB`), 18.4k-context pure decode `15.0 -> 38.0 tok/s` (`2.56x`).
- **Full 3-head co-design**: `55.9–60.2 tok/s` on 18k coding agents, `44.6–51.5 tok/s` at 52.4k context, cutting 10-request SSD traffic another `75.8%–79.1%` over 2-head routing+prefetch at identical RAM, and reaching `60.4 tok/s` coding warm (`¥6.40 / 1M` 24/7 amortized) with up to `34.8x` lower 50k SSD traffic (`66.1 -> 1.9 GiB`).
- **Live 5-mode full-stack serving (`r = 0.48`, `K = 176` sync hot-init)**: `18.82 -> 38.75 tok/s` (`2.06x`, Calibrated), `36.30 tok/s` (`1.93x`, 3-action Elastic-K), `33.15 tok/s` (`1.76x`, Zero-Shot Online with zero offline calibration), and `31.93 tok/s` (`1.70x`, Entropy-Gated + Clique Prefetch).
- **Accuracy & iso-RAM 2-bit comparison**: statistically indistinguishable from exact lossless offload across 628 paired tasks spanning 3 MoE families (`MATH-500` exact 85/100 level-by-level tie at `54.11 tok/s`, `p = 1.000`; `MBPP+` 94/100 at `47.67 tok/s`), running `1.92x–3.07x` faster than iso-RAM 2-bit Trellis (`oQ2h` on stock `oMLX 0.8.9`) with nearly half the WikiText-2 perplexity drift (`+2.99%` vs. `+5.43%`).

---

## Quick Start

Requires macOS on Apple Silicon, Python `>= 3.11`, `mlx >= 0.24.0`, and `oMLX >= 0.8.9`.

```bash
pip install -e .
```

### 1. Zero-Calibration Online Serving (No Offline Profiling)

Launch `omlx serve` directly with the online sensitivity proxy, token-adaptive entropy gate, and co-activation clique prefetcher:

```bash
unset OMLX_STEER_PROFILES
OMLX_HOTROUTE_REPO="$(pwd)" \
OMLX_HOTROUTE_PROFILE=zero_shot_online \
OMLX_HOTROUTE_ZERO_SHOT_ONLINE=1 \
OMLX_HOTROUTE_ENTROPY_GATE=1 \
OMLX_HOTROUTE_CLIQUE_PREFETCH=1 \
OMLX_V41_PREFETCH_DEPTH=2 \
omlx serve --model-dir /Volumes/Models/omlx-models --host 127.0.0.1 --port 8080
```

### 2. Calibrated 3-Head Pipeline (`DeepSeek-V4.1`, `Qwen4`, `NemoChonk-Nano`, `GLM-5.3`)

Auto-detect model family from `config.json`, calibrate Head 0/1/2, and print an isolated `omlx serve` launch command:

```bash
luckyroute auto \
  --model-dir /Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214 \
  --resident-fraction 0.50
```

Or run the explicit DeepSeek-V4.1 calibration steps:

```bash
PYTHONPATH=. python3 -m luckyroute.cli calibrate \
  --model-dir /Volumes/Models/omlx-models/DeepSeek-V4.1-Flash-1214 \
  --corpus-root /path/to/local/codebase
```

### 3. Tests & Paper Reproduction

```bash
# Unit tests, slot-conservation checks, and Metal 0.0-ULP / 5.96e-8 parity suite
PYTHONPATH=. pytest -q

# CPU-only artifact, bootstrap CI, pricing, and LaTeX checks
./scripts/reproduce_paper.sh --cpu-only

# Live GPU benchmarks and SVG plot generation (requires local checkpoints on M2 Ultra)
PYTHONPATH=. python3 -m luckyroute.cli eval-pareto
PYTHONPATH=. python3 -m luckyroute.cli bench-standard
PYTHONPATH=. python3 -m luckyroute.cli plot
```

See Appendix D of [docs/paper/luckyroute_paper.pdf](docs/paper/luckyroute_paper.pdf) and [benchmarks/harness_common.py](benchmarks/harness_common.py) for the exact 1-to-1 mapping between every table configuration below and its CLI preset.

---

## How It Works

### Depth-Sensitivity Decay Across 4 MoE Architectures

Full-vocabulary KL profiling shows that routing perturbation sensitivity drops by 1.5–2.4 orders of magnitude from shallow to deep layers across four distinct routing functions and hybrid backbones (the three non-DeepSeek models are evaluated on 1,024 disjoint external HumanEval+GSM8K tokens with 95% block-bootstrap CIs):

- `DeepSeek-V4.1-Flash-1214` (40L, 384E/top-6, `sqrtsoftplus`, MLA+CSA2): `238x` max/min KL decay (`L01: 0.0761` -> `L39: 0.00032`); local substitution sweep fits $K(s) = 3.093\,s^{2.361}$ ($R^2 = 0.9989$ on $s \in [0.215, 0.354]$).
- `Qwen4-35B-A3B-oQ4e-mtp` (40L, 256E/top-8, `softmax`, Gated DeltaNet+QSA+PLE): `35.2x` external-1024 (`98.5x` on 256-token probe).
- `NemoChonk-Nano-95B-oQ4e-mtp` (28 MoE L, 512E/top-10, normalized `sigmoid`, Shortcut Latent MoE+Mamba2-GDP): `223.1x` at `r = 0.72` (64 GB M5 Pro residency parity; `31.4x` at `r = 0.48`).
- `GLM-5.3-Flash-oQ4e-mtp` (42 MoE L, 288E/top-8, grouped `sigmoid`, KDA+DSA+Hyper-Connections): `42.4x` max/min decay (`8.4x` shallow/deep) at `r = 0.48`.

### Three-Head Co-Design

1. **Head 0 — Sensitivity-Aware Capacity Allocator (`luckyroute/joint_allocator.py`)**: Frequency-only allocators park 232–240 resident slots per layer on deep layers (`L37–L39`, `KL = 0.00032`) while under-provisioning shallow layers. Head 0 solves a Lagrangian relaxation under $\sum_L C_L = C_{\text{tot}}$ (zero extra RAM), moving 700–1,000 slots from `L24–L39` (`175 -> 141` avg) into `L00–L23` (`210 -> 231` / `190 -> 216` avg) and attention-boundary layers (`L15/L19/L23`). Held-out validation-only optimization matches live-calibrated KL within `0.18%` (`0.2832` vs. `0.2827`).
2. **Head 1 — Redundancy-Modulated & 2-Stage Speculative Batch-Union Router (`luckyroute/metal_kernels.py`)**: Runs in a single-threadgroup Metal kernel (`hotroute_spec_batch_union`, `7.8–8.9 us/layer` on idle M2 Ultra, `5.96e-8` max FP32 weight deviation vs. NumPy reference). Applies a depth-increasing cold-expert margin penalty scaled by live spectral cosine similarity $\max_{r \in R_L} \langle u_c, u_r \rangle$ against the dynamic LFU resident set $R_L$, protects Rank-0 (`rank0_scales`) and anchor token 0 (`spec_anchor_scale = 0.85`), normalizes combination weights from unperturbed scores, and executes **Stage-2 Batch-Union Free-Riding**: once any token in an `nb`-token verify batch commits to fetching cold expert `e`, Stage 2 zeroes `e`'s penalty for all other tokens in the batch (provably zero extra SSD reads; `has_cold` fast-exit skips Stage 2 on ~90% of layer calls). Optional extensions add zero-parameter token-adaptive entropy gating (`luckyroute/dynamic_router.py`) and 3-action Elastic-K (`Fetch / Substitute / Drop`, `luckyroute/elastic_topk.py`).
3. **Head 2 — `DirectLogitRes` Multi-Horizon Prefetcher (`luckyroute/prefetch_head.py`)**: A `5120 -> 64 -> 384` (`28.53 MB`, trained across 40 layers in `77s`) residual lookahead network at horizons `m = 1, 2`. Conditioning on Head 1's effective routing bias avoids wasting NVMe bandwidth on rerouted cold experts, lifting `m = 1` surviving-miss F1 from `71.31% -> 74.60%` (`L01->L02 +19.9%`, `L14->L15 +21.1%`, `L19->L20 +14.5%`) and cutting cold misses by `21.2%–25.1%` even under `0.0-ULP` lossless routing.

### Decomposed Architecture Modules

- **Speculative & Burst Routing**: `luckyroute/burst_spec.py` (`_burst_*` helpers)
- **Cross-Model Generalization Eval**: `luckyroute/generalize_eval.py` (`_generalize_*` helpers)
- **Tiered Precision & Allocation**: `luckyroute/tiered_precision.py` (`_tiered_*` helpers)
- **Batch Scheduling & Union Routing**: `luckyroute/batch_scheduler.py` (`_batch_*` helpers)
- **oMLX Plugin & Runtime**: `luckyroute/omlx_plugin.py` (`_omlx_*` helpers)
- **Online Routing & Calibration**: `luckyroute/online_luckyroute.py` (`_online_*` helpers)
- **Unified Engine**: `luckyroute/unified_engine.py` (`_unified_*` helpers)
- **Dynamic Routing & Gating**: `luckyroute/dynamic_router.py` (`_dynamic_*` helpers)

![Depth Sensitivity & Head 2 Co-Design](docs/figures/fig1_depth_sensitivity_head2.svg)

![LuckyRoute 3-Head Joint Co-Design](docs/figures/fig5_joint_breakthrough_io.svg)

![Cross-Architecture Universality](docs/figures/fig4_cross_arch_universality.svg)

---

## Live Hardware Benchmarks (192 GB Apple M2 Ultra)

All live benchmarks below run on a 192 GB M2 Ultra Mac Studio (`Mac14,14`, `iogpu.wired_limit_mb=176128`) against unmodified official checkpoints with `omlx-steer` disabled (`PristineServerSession` hard guard). CPU trace simulations are reported separately in the next section.

### 1. Live 5-Mode Full-Stack Serving (`DeepSeek-V4.1-Flash-1214`, `r = 0.48`)

End-to-end `omlx serve` sweep across 4 measured coding, editing, systems-reasoning, and prefix-cached repository prompts (following uncounted warmup/prime turns) under bounded synchronous hot-init (`K = 176`) and prefill host-sync guards:

| Live Serving Mode | Mean `tok/s` | Speedup | Coding Peak `tok/s` | Mean TTFT (s) | MoE Hit % | Total SSD Read (GB) |
|---|---:|---:|---:|---:|---:|---:|
| Lossless Kernels Only | 18.82 | 1.00x | 20.8 | 17.46 | 90.05% | 332.5 |
| Calibrated LuckyRoute | 38.75 | 2.06x | 43.7 | 15.91 | 93.72% | 201.8 (-39.3%) |
| Elastic-K (Fetch / Substitute / Drop) | 36.30 | 1.93x | 44.7 | 16.00 | 92.80% | 210.7 (-36.6%) |
| Zero-Shot Online (0 offline calibration) | 33.15 | 1.76x | 44.0 | 15.65 | 93.12% | 218.2 (-34.4%) |
| Entropy-Gated + Clique Prefetch | 31.93 | 1.70x | 35.8 | 16.98 | 93.22% | 217.7 (-34.5%) |

`Zero-Shot Online` reaches `85.5%` of calibrated throughput (`33.15` vs. `38.75 tok/s`) with the lowest mean TTFT (`15.65 s`) and zero offline calibration traces; `Elastic-K` reaches `93.7%` of calibrated mean throughput and peaks at `44.7 tok/s` (`4.68` MTP tok/cyc) on coding generation.

### 2. 20-Task Executable Suite + 18.4k-Token Coding Agent (`omlx serve` + DSpark MTP)

20 tasks at `temperature=0.0`, `max_tokens=448` (10 Python unit-tested tasks + 5 multi-step math tasks + 5 strict JSON function-calling tasks), followed by an 18,444-token prefix-cached repository code-review turn:

| Configuration | 20-Task Pass@1 (Py / Math / JSON) | 20-Task Mean `tok/s` (Peak) | Mean Hit % | Mean MTP `tok/cyc` (Acc%) | 20-Task SSD Read | Mean GPU W | 18.4k Pure Decode (`backbone` / `tok/s`) | 18.4k MTP (`tok/cyc` / Acc%) | 18.4k SSD Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kernels Only *(0.0-ULP exact)* | 18/20 (8/10 · 5/5 · 5/5) | 20.73 (25.7) | 90.68% | 4.81 (85.7%) | 1,401.4 GB | 6.8 W | 21.07s (15.0) | 3.40 (76.7%) | *(incl. uncached prefill)* |
| Head 1+2 (Balanced) | 19/20 (9/10 · 5/5 · 5/5) | 46.74 (64.0, 2.25x) | 98.67% | 4.63 (83.2%) | 170.1 GB (-8.2x) | 39.7 W | 11.37s (27.6, 1.85x) | 3.76 (78.6%) | 33.3 GB |
| Head 1+2 (Fast) | 19/20 (9/10 · 5/5 · 5/5) | 53.30 (72.7, 2.57x) | 99.19% | 4.57 (82.9%) | 110.5 GB (-12.7x) | 49.8 W | 10.08s (30.8, 2.09x) | 2.88 (70.5%) | 17.4 GB |
| Head 1+2 (Batch-Union) | 19/20 (9/10 · 5/5 · 5/5) | 53.38 (75.4, 2.58x) | 99.28% | 4.52 (82.5%) | 101.8 GB (-13.8x) | 50.2 W | 8.22s (38.0, 2.56x) | 4.05 (77.5%) | 16.2 GB |

Adding fused Stage-2 Batch-Union and Rank-0 protection over `Head 1+2 (Fast)` restores 18.4k DSpark MTP acceptance from `70.5%` (`2.88 tok/cyc`) to `77.5%` (`4.05 tok/cyc`, above the `3.40` exact baseline), cutting pure backbone decode time from `21.07s` to `8.22s` (`2.56x`) while lowering decode SSD reads from `17.4` to `16.2 GB`.

![20-Task Standard & 15k-Context Agent Results](docs/figures/fig3_standard_20task_15k.svg)

### 3. 3-Head Joint Co-Design (`128.87 GiB` = `7,680` Slots Conserved)

10-request multi-context benchmark comparing 2-head routing+prefetch (`Head 1+2 (Batch-Union)`) against full 3-head LuckyRoute with Head 0 capacity reallocation under the exact same `128.87 GiB` unified-RAM slot budget:

| Configuration (Identical `128.87 GiB` RAM) | Guards | Warm Coding / Merge `tok/s` | 18k-Ctx Code `tok/s` (MTP / Hit / SSD) | 52.4k-Ctx Code `tok/s` (Hit / SSD) | 52.4k-Ctx Review `tok/s` (SSD) | Total Misses (10 Reqs / SSD) |
|---|---:|---:|---|---|---|---:|
| Head 1+2 (Batch-Union) | 3/5 | 39.8 / 46.0 | 48.8 (5.93, 97.7%, 27.5 GB) | 46.6 *(49k cache)* | 40.5 (17.4 GB) | 23,513 (431.7 GB) |
| LuckyRoute (Base) | 4/5 | 46.3 / 55.6 | 55.9 (5.93, 99.3%, 8.4 GB) | 43.4 (99.5%, 6.8 GB) | 44.6 (7.8 GB) | 5,685 (104.4 GB, -75.8%) |
| LuckyRoute (Turbo) | 3/5 | 52.9 / 57.7 | 60.2 (6.04, 99.5%, 5.9 GB) | 51.5 (99.6–99.7%, 4.7–5.0 GB) | 47.3 (5.0–6.6 GB) | 4,572–4,922 (83.9–90.4 GB, -79.1%) |

40-layer profiling (`Head 1+2` -> `LuckyRoute (Turbo)`): per-cycle SSD misses drop `11.18 -> 5.69 (-49.1%)`, per-cycle SSD stall drops `29.49 -> 16.03 ms/cycle`, and zero-miss layer calls rise `79.6% -> 87.9%`. Marginal electricity at 52.4k context is `¥0.50 / 1M` output tokens (`¥7.42 / 1M` 24/7 amortized).

### 4. 2x2 Kernel–Algorithm Orthogonality & Head-0 Single-Head Ablation (`SpeedBench`, `n = 3`, 95% CIs)

Evaluated via `benchmarks/speed_bench.py` (`--repeats 3 --ctx-tiers 16k 50k`) to separate lossless 0.0-ULP Metal/I/O engine kernels from LuckyRoute's 3-head algorithm:

| Configuration | Coding Warm `tok/s` (95% CI) | ZH Switch `tok/s` | 16k Cached `tok/s` (SSD) | 50k Cached `tok/s` (SSD) | Mean Hit % | GPU W | 24/7 Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock Baseline *(stock kernels, uniform slots)* | 24.9 [18.8, 31.1] | 13.3 | 17.2 (66.9 GiB) | 17.1 (66.1 GiB) | 94.43% | 15.3 W | ¥15.02 |
| LuckyRoute (Stock Kernels) *(3-Head, stock kernels)* | 37.4 [31.4, 43.4] | 25.0 | 29.8 (1.9 GiB) | 28.5 (1.9 GiB) | 99.18% | 24.7 W | ¥10.03 |
| Kernels Only *(0.0-ULP Metal/I/O kernels, LuckyRoute OFF)* | 24.7 [17.0, 32.4] | 14.3 | 17.9 (52.7 GiB) | 17.6 (56.0 GiB) | 95.43% | 13.8 W | ¥15.17 |
| Head 0 Only *(capacity reallocation only, 0.0-ULP)* | 23.9 [16.6, 31.3] | 12.7 | 17.4 (62.1 GiB) | 19.8 (64.2 GiB) | 94.80% | 13.4 W | ¥15.65 |
| LuckyRoute (Base) *(3-Head + 0.0-ULP kernels)* | 54.0 [43.6, 64.5] | 30.8 | 41.7 (4.3 GiB) | 47.5 (2.2 GiB) | 99.18% | 49.5 W | ¥7.14 |
| LuckyRoute (Balanced) *(live-calibrated Pareto)* | 60.4 [50.4, 70.4] | 30.9 | 42.6 (3.9 GiB) | 42.8 (6.5 GiB) | 99.17% | 50.6 W | ¥6.40 |
| LuckyRoute (Speed) *(high-throughput tier)* | 56.5 [48.4, 64.6] | 30.4 | 44.6 (2.3 GiB) | 45.5 (2.0 GiB) | 99.40% | 50.0 W | ¥6.84 |

0.0-ULP Metal/I/O kernels alone yield `1.03x` at 50k context (`17.1 -> 17.6 tok/s`) because NVMe stalls hold the GPU at `13.8–15.3 W`. LuckyRoute on stock kernels cuts 50k SSD reads `34.8x` (`66.1 -> 1.9 GiB`) for `1.50x–2.13x` speedup; once I/O stalls clear, the 0.0-ULP compute kernels contribute another `1.44x–1.67x` (`37.4 -> 60.4 tok/s` warm, `28.5 -> 47.5 tok/s` at 50k, lifting GPU draw to `50.6 W`). `Head 0 Only` confirms that thinning deep-layer slots without Head 1 lowers hit rate slightly (`95.43% -> 94.80%`), showing why capacity and routing must be co-designed.

![2x2 Orthogonality & LuckyRoute Pareto Tiers](docs/figures/fig7_orthogonality_2x2.svg)

### 5. Multi-Model Live A/B & Iso-RAM 2-Bit Trellis (`oQ2h`) Comparison

Same-hardware M2 Ultra `omlx serve` comparison across four MoE families and unmodified `oMLX 0.8.9` 2-bit Trellis (`oQ2h`) at matched unified RAM (`~146–150 GiB`):

| Model & Configuration | Cold | Coding Warm (Speedup) | ZH Switch | 16k / 50k | Warm SSD Cut | 24/7 Cost |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4.1: Kernels Only (FP4/FP8, `r=0.50`) | 17.8 | 24.2 (1.00x) | 15.3 | 18.0 / 20.4 | 1.0x | ¥15.52 |
| DeepSeek-V4.1: 2-bit Trellis (`oQ2h`, stock 0.8.9, `r=0.80`) | 14.8 | 29.6 (1.22x) | 19.9 | 19.7 / 23.3 | 100% hit | ¥12.70 |
| DeepSeek-V4.1: LuckyRoute (FP4/FP8, `r=0.50`) | 45.5 | 56.9 (2.35x) | 32.3 | 37.6 / 48.2 | 14.8x | ¥6.78 |
| GLM-5.3-Flash: Stock Baseline (`r=0.48`, 14.1 MB/E) | 5.1 | 6.0 (1.00x) | 5.9 | 5.0 / — | 1.0x | ¥61.18 |
| GLM-5.3-Flash: LuckyRoute (Balanced) | 8.0 | 13.5 (2.25x) | 12.1 | 10.1 / — | 3.26x | ¥27.72 |
| GLM-5.3-Flash: LuckyRoute (Speed) | 9.9 | 15.9 (2.65x) | 14.1 | 12.2 / — | 5.23x | ¥23.53 |
| NemoChonk-Nano-95B: Stock Baseline (`r=0.48`, 3.3 MB/E) | 21.5 | 33.5 (1.00x) | 32.2 | 30.0 / — | 1.0x | ¥11.16 |
| NemoChonk-Nano-95B: LuckyRoute (`r=0.48`) | 33.2 | 41.1 (1.23x) | 39.8 | 36.7 / — | 5.2x | ¥9.13 |
| NemoChonk-Nano-95B: Stock Baseline (`r=0.72`, 64 GB parity) | 30.0 | 43.0 (1.00x) | 41.7 | 35.9 / — | 1.0x | ¥8.76 |
| NemoChonk-Nano-95B: LuckyRoute (`r=0.72`) | 31.6 | 44.9 (1.04x) | 36.1 | 38.9 / — | 4.0x | ¥8.38 |
| Qwen4-35B-A3B: Stock Baseline (`r=0.48`, 1.8 MB/E) | 42.7 | 46.8 (1.00x) | 45.0 | 40.5 / — | 1.0x | ¥7.90 |
| Qwen4-35B-A3B: LuckyRoute (Fused Softmax) | 36.8 | 57.9 (1.24x) | 52.8 | 45.5 / — | 4.6x | ¥6.39 |

![Controlled Live Multi-Model A/B](docs/figures/fig8_multimodel_live_ab.svg)

### 6. Accuracy (`QualityBench`, 628 Paired Tasks) & Continuous `WikiText-2` Perplexity

Paired evaluation (`max_tokens=1536` for code, `2048` for competition math, two-sided exact paired McNemar tests):

| Model & Benchmark | Exact Baseline | Base `tok/s` | LuckyRoute Score | ON `tok/s` | Speedup | McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| DS-V4.1 `HumanEval` (164): Balanced / Full | 159/164 (96.95%) | 20.63 | 157/164 / 157/164 (95.73%) | 56.18 / 54.83 | 2.72x | 0.727 |
| DS-V4.1 `GSM8K` (100): Balanced / Full | 96/100 (96.00%) | 22.20 | 97/100 / 98/100 (98.0%, 0 trunc) | 53.84 / 53.61 | 2.43x | 1.000 |
| DS-V4.1 `NIAH` (5k–41k, 4 depths) | 4/4 (100%) | 12.45 | 4/4 / 4/4 (100%) | 46.28 / 42.48 | 3.72x | 1.000 |
| DS-V4.1 `MATH-500` (100, stratified L1–L5) | 85/100 (85.0%, L5 15/20) | 22.50 | 85/100 (85.0%, L5 15/20) | 54.11 | 2.40x | 1.000 |
|   vs. 2-bit Trellis (`oQ2h`, stock 0.8.9) | 88/100 (88.0%, L5 16/20) | 28.85 | 85/100 (85.0%, L5 15/20) | 54.11 | 1.88x | 0.453 |
| DS-V4.1 `MBPP+` (100, EvalPlus strict) | 96/100 (96.0%) | 18.91 | 94/100 (94.0%) | 47.67 | 2.52x | 0.500 |
|   vs. 2-bit Trellis (`oQ2h`, stock 0.8.9) | 95/100 (95.0%) | 24.46 | 94/100 (94.0%) | 47.67 | 1.95x | 1.000 |
| DS-V4.1 Pooled vs. Exact (468 tasks) | 440/468 (94.02%) | — | 438/468 (93.59%) | — | 2.40x–3.72x | n.s. |
| Nano-95B (`r=0.48`) HumanEval-40 / GSM8K-40 | 37/40 / 39/40 | 41.0 / 42.1 | 37/40 / 39/40 (76/80) | 55.4 / 53.9 | 1.35x / 1.28x | 1.000 |
| Qwen4-35B (`r=0.48`) HumanEval-40 / GSM8K-40 | 38/40 / 38/40 | 58.2 / 62.5 | 37/40 / 39/40 (76/80) | 87.9 / 72.3 | 1.51x / 1.16x | 1.000 |

Teacher-forced continuous `WikiText-2` test perplexity (2,048 tokens across 4x512 chunks, disjoint validation-warmed `7,680` slots, identical token IDs):

| Method (2,048 WikiText-2 Test Tokens) | PPL ($\Delta$ vs. FP4) | Full-Vocab KL | Top-1 / Top-5 | Cold Miss % | Base Weights |
|---|---:|---:|---:|---:|---|
| Exact Baseline (FP4/FP8, 0.0 ULP) | 2.9953 (+0.00%) | 0.0000 | 100.0% / 100.0% | 20.64% | Unmodified |
| 2-bit Trellis (`oQ2h`, stock `oMLX 0.8.9`, `r=0.80`) | 3.1578 (+5.43%) | — | — | — | Re-quantized 2-bit |
| Uniform Penalty ($\delta=0.40$, uniform slots) | 3.0886 (+3.12%) | 0.1038 | 92.43% / 99.17% | 6.48% | Unmodified |
| Margin-Bounded CECAR ($\tau=0.40$, uniform slots) | 3.0785 (+2.78%) | 0.1029 | 92.68% / 99.02% | 6.74% | Unmodified |
| LuckyRoute (Iso-Miss, Head 0+1+Rank-0) | 3.0854 (+3.01%) | 0.0829 (-19.5%) | 93.16% / 99.41% | 8.41% | Unmodified |
| Entropy-Gated LuckyRoute (Iso-Miss) | 3.0849 (+2.99%) | 0.0896 (-12.9%) | 93.16% / 99.27% | 7.55% | Unmodified |
| LuckyRoute (Aggressive Static, no Batch-Union) | 3.5710 (+19.22%) | 0.2422 | 87.99% / 97.95% | 4.46% | Unmodified |
| Entropy-Gated LuckyRoute (Aggressive) | 3.2023 (+6.91%, -64% $\Delta$) | 0.1370 (-43.5%) | 90.72% / 99.02% | 6.00% | Unmodified |

### 7. Cross-Architecture Offline Characterization, Long-Context Prefetch Ablation & `nb=5` Pareto Sweep

Cross-architecture streaming evaluation via [luckyroute/generalize_eval.py](luckyroute/generalize_eval.py) (`F_NOCACHE` streaming in `<6 GB` peak RAM, external 1,024-token HumanEval+GSM8K splits):
- `Qwen4-35B-A3B-oQ4e-mtp` (`r=0.48`): `35.22x` max/min KL decay (`5.10x` shallow/deep), Head 1+2 (Balanced) cuts `-79.7%` cold misses at `KL = 0.0710` (95% CI `[0.0405, 0.1156]`), `Top-5 = 99.7%`, and `5/6` Head 2 DLR pairs show `+4.6%` to `+16.3%` F1 gain.
- `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`: at `r=0.48`, `31.4x` max/min (`4.1x` shallow/deep), `-71.0%` misses (`96.26%` hit) at `KL = 0.0344`, `Top-5 = 99.9%`; at `r=0.72` (64 GB M5 Pro parity), `223.1x` max/min (`10.7x` shallow/deep), `-61.4%` misses (`98.51%` hit) at `KL = 0.0104`, `Top-1 = 97.8%`, `Top-5 = 100.0%`, `PPL = -0.04%` (Fast tier: `-67.6%` misses, `98.75%` hit).
- `Jundot/GLM-5.3-Flash-oQ4e-mtp` (`r=0.48`): `42.36x` max/min (`8.44x` shallow/deep), `-75.9%` cold misses (`94.16%` hit) at `KL = 0.0609` (95% CI `[0.0340, 0.0912]`, `-20.3%` lower KL than uniform), `Top-1 = 96.6%`, `Top-5 = 99.9%`, `L40->L41 +8.6%` Head 2 DLR F1 (`43.0% -> 51.6%`).

Long-context scaling (17k & 50.4k prefix-cached coding agent, 320 output tokens, 5/5 executable correctness guards):

| Configuration | Guards | Short Mean (Peak) | 17k-Ctx Decode `tok/s` (MTP / Hit / SSD) | 50.4k-Ctx Decode `tok/s` (MTP / Hit / SSD) | 50.4k GPU W |
|---|---:|---:|---|---|---:|
| Kernels Only *(0.0-ULP exact)* | 5/5 | 18.4 (24.4) | 15.3 (4.27, 84.7%) | 19.8 (5.00, 86.0%) | 25.8 W |
| Head 1+2 (Stock Prefetch) | 5/5 | 42.1 (62.0) | 40.4 (4.85, 98.8%, 14.2 GB) | 48.4 (4.44, 99.4%, 7.7 GB) | 49.2 W |
| Head 1+2 (No-Sync Pipe) | 5/5 | 41.5 (53.9) | 34.1 *(skips prefetch on warm layers)* | 41.2 *(rollback overhead)* | 43.1 W |
| Head 1+2 (Batch-Union) | 5/5 | 47.8 (65.5) | 43.7 (4.05, 99.1%, 12.3 GB, 2.86x) | 54.7 (5.42 / 86.5%, 99.3%, 8.2 GB, 2.76x) | 52.4 W |
| Head 1+2 (Turbo) | 5/5 | 50.8 (73.2) | 42.3 (3.95, 99.1%, 12.4 GB, 2.76x) | 54.3 (4.92 / 84.3%, 99.6%, 5.2 GB) | 57.5 W |

256-token probe quality vs. fused `nb = 5` throughput Pareto sweep (use the 2,048-token `WikiText-2` table above for continuous perplexity; small-sample variance on 256 tokens accounts for negative $\Delta$PPL noise):

| Configuration | Held-Out PPL ($\Delta$) | Full-Vocab KL | Top-1 / Top-5 | Fused `nb=5` Mean Cycle (`p50`) | Eff. Agent `tok/s` (`p50`) | MoE Hit % | SSD Read (30 cyc) | GPU W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kernels Only *(0.0-ULP exact)* | 8.531 (+0.00%) | 0.0000 | 100% / 100% | 233.1 ms (221.7) | 19.2 (20.2) | 93.04% | 28,186 MB | 6.3 W |
| Head 2 Only *(0.0-ULP lossless)* | 8.531 (+0.00%) | 0.0000 | 100% / 100% | 161.8 ms (151.2) | 27.7 (29.6, 1.44x) | 95.47% | 18,378 MB | 11.3 W |
| Uniform Penalty *(ablation)* | 8.618 (+1.02%) | 0.1773 | 86.7% / 99.0% | 74.9 ms (67.2) | 59.8 (66.7) | 99.41% | 2,349 MB | 47.0 W |
| Head 1+2 (Conservative) | 8.090 (-5.17%) | 0.0640 | 92.0% / 99.3% | 88.5 ms (81.7) | 50.6 (54.9, 2.63x) | 98.81% | 4,751 MB | 35.0 W |
| Head 1+2 (Balanced) | 8.561 (+0.36%) | 0.0847 | 91.7% / 99.7% | 79.6 ms (73.2) | 56.3 (61.2, 2.93x) | 99.23% | 3,066 MB | 41.2 W |
| Head 1+2 (Fast) | 8.292 (-2.79%) | 0.1421 | 87.0% / 99.3% | 72.5 ms (65.2) | 61.8 (68.7, 3.21x) | 99.53% | 1,865 MB (-15.1x) | 48.3 W |
| Head 1+2 (Max Speed) | 9.447 (+10.74%) | 0.3523 | 77.1% / 97.0% | 70.8 ms | 63.2 (3.29x) | 99.87% | 520 MB | 51.1 W |

![Quality vs Speed Pareto Frontier](docs/figures/fig2_pareto_frontier.svg)

---

## Hardware-Calibrated CPU Trace Simulations

While `Zero-Shot Online`, `Elastic-K`, and `Entropy-Gated + Clique` are verified live on M2 Ultra `omlx serve` (Table 1 above), three broader multi-family extensions are evaluated via deterministic, CPU-only trace simulations anchored to M2 Ultra latency/bandwidth telemetry and real 40-layer router traces:

- **Online Primal-Dual Slot Reallocation & Co-Activation Clique Eviction (`luckyroute/online_luckyroute.py`)**: Physics-derived cold-start depth proxy achieves mean Spearman $\rho = 0.9465$ across 5 MoE checkpoints; Entropic Mirror Descent cuts 40-layer DeepSeek-V4.1 validation-trace KL by `-77.9%` vs. equal-miss uniform penalty with zero offline calibration; `CoActivationCliqueCache` cuts multi-topic switch demand misses by `-28.8%` vs. LFU and `-6.8%` vs. LRU (`-12.6%` post-switch).
- **Cache-Aware Adaptive Burst & Tree Speculation (`luckyroute/burst_spec.py`, `luckyroute/unified_engine.py`)**: Across 5 MoE families x 4 regimes (20 cells), blind `d = 12` burst speculation regresses throughput on `18/20` cells due to cold-expert union fan-out; adaptive burst width + cache-guided tree pruning achieves `20/20` non-regression (`2.95x` geomean vs. Exact Baseline, `1.48x` vs. Static Calibrated).
- **3-Tier Mixed-Precision Hierarchy (`4-bit Hot RAM -> 2-bit Warm RAM -> 4-bit Cold SSD`, `luckyroute/tiered_precision.py`)**: Byte-budgeted KKT solver cuts 40-layer DeepSeek-V4.1 validation-trace SSD misses by `-64.8%` at `+0.23%` estimated $\Delta$PPL (vs. `+5.43%` for uniform 2-bit), and automatically backs off (`C_2 -> 4.0` slots, `0%` regression) when its shadow-price-free break-even condition fails on saturated caches (`Qwen4-35B` `r = 0.85`, where uniform 2-bit regresses throughput by `-27%`).

---

## Limitations & Upstream Status

- **Single live hardware host so far**: All live GPU/NVMe numbers were measured on one 192 GB M2 Ultra Mac Studio. The 64 GB M5 Pro Mac mini regime is currently emulated on M2 Ultra at `r = 0.72` residency; the one-command second-hardware reproduction kit ([scripts/m5_pro_setup_and_bench.sh](scripts/m5_pro_setup_and_bench.sh), [docs/M5_PRO_RUNBOOK.md](docs/M5_PRO_RUNBOOK.md)) is ready in the repo and awaiting a live run on physical M5 Pro 64 GB hardware.
- **Bounded routing shaping vs. lossless prefetch**: Head 2 prefetching and Stage-2 Batch-Union Free-Riding are strictly lossless (`0.0-ULP` routing decisions), whereas Head 1 applies bounded cold-expert penalties that trade minor distribution shift (`+2.99%` WikiText-2 PPL at iso-miss) for lower NVMe traffic. Head 2 lookahead F1 gains concentrate on attention/SSM boundary transitions rather than uniformly across all layer pairs.
- **Upstream PR status**: All `0.0-ULP` engine/I/O patches are kept separate from LuckyRoute's algorithmic gains (isolated in Table 4's `2x2` matrix). Currently **4 upstream PRs are open under review** — `jundot/omlx` (`#6684` DSpark prefix-cache context snapshot, `#6685` short cached suffix fusion & batch token drain), `Neywa-Labs/mlx-vlm` (`#3059` `MADV_RANDOM` + 64-bit page-aligned `MADV_WILLNEED` Engram prefetching, `16.53x` cold 1,024-row lookup), and `vllm-project/vllm-metal` (`#1721` `F_RDAHEAD=0` on offloaded expert checkpoint FDs) — while additional `oMLX` Metal decode and `SlotCache` patches (`#7085`, `#7086`, `#7090`) await manual PR-template sign-off to reopen. None are merged yet.

---

## Repository Layout

- `luckyroute/joint_allocator.py`: Head 0 + Head 1 Lagrangian joint capacity–penalty solver (`sum_L C_L = const`).
- `luckyroute/metal_kernels.py`: Single-threadgroup fused Metal `hotroute_spec_batch_union` kernel (2-stage Batch-Union Free-Ride, Rank-0 protection, `has_cold` fast-exit).
- `luckyroute/prefetch_head.py`: Head 2 (`DirectLogitRes`, `5120 -> 64 -> 384`, 28.53 MB), Rank-32 residual baseline, and 32-dim spectral expert embeddings.
- `luckyroute/dynamic_router.py`, `luckyroute/elastic_topk.py`: Token-adaptive entropy gating and 3-action (`Fetch / Substitute / Drop`) Elastic-K Metal routing.
- `luckyroute/online_luckyroute.py`, `luckyroute/burst_spec.py`, `luckyroute/tiered_precision.py`, `luckyroute/unified_engine.py`: Zero-calibration online primal-dual control, co-activation clique cache, adaptive burst/tree speculation, and 3-tier `4b/2b/SSD` mixed-precision allocator.
- `luckyroute/generalize_eval.py`: Cross-architecture `F_NOCACHE` low-memory (`<6 GB` RAM) evaluator for `qwen4_moe`, `mistral_large5`/`nemochonk`, and `glm5_next`.
- `luckyroute/omlx_plugin.py`: Live `HotRouteRuntime` hook for `oMLX` with dynamic LFU slot tracking, Empty-Slot Exact Warmup Guard, and Metal dispatch.
- `benchmarks/harness_common.py`, `benchmarks/quality_bench.py`, `benchmarks/speed_bench.py`: Zero-steering benchmark harness (`2x2` orthogonality matrix, multi-model live A/B, 628-task `QualityBench`, Wilson 95% CIs, paired McNemar tests).
- `scripts/m5_pro_setup_and_bench.sh`, `docs/M5_PRO_RUNBOOK.md`: Second-hardware validation kit for M5 Pro 64 GB Mac mini.
- `docs/RSI_ARCHITECTURE_SPEC.md`: Follow-up cross-device runtime policy controller design specification.
- `docs/paper/`: Paper manuscript (`luckyroute_paper.tex`, `appendix.tex`, `luckyroute_paper.pdf`) and `references.bib`.
- `tests/`: Unit, slot-conservation, trace-ablation, and Metal parity test suite.

## License

Apache-2.0.
