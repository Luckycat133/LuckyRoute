# Paper Draft Outline: *HotRoute*

**Working Title**: *HotRoute: Co-Designing Residency-Aware Routing, Speculative Batch-Union Budgeting, and Multi-Horizon Prefetching for SSD-Offloaded MoE LLMs*

## Abstract (Draft)
Deploying 400B+ parameter Mixture-of-Experts (MoE) LLMs on unified-memory desktop workstations requires offloading cold experts to NVMe SSDs. When combined with multi-token speculative decoding (MTP), verifying a 5-token draft batch fans out across dozens of cold experts per layer, reading 1.5–1.9 GB from SSD per cycle and starving the GPU at `< 10 W` (`15–20 tok/s`). Pure lossless prefetching cannot break this bandwidth wall because SSD read latency (`~190 ms`) exceeds the GPU compute window (`~60 ms`). We present **HotRoute**, a zero-weight-mutation `7.19 MB` sidecar and fused GPU routing kernel built around three empirical findings on 475 GB `DeepSeek-V4.1-Flash-1214`:
1. **238× Exponential Depth-Sensitivity Decay**: Routing perturbation KL decreases by >2 orders of magnitude from shallow (`L01`) to deep (`L39`) layers.
2. **Co-Design Synergy**: Filtering low-margin cold misses via depth-tapered, functional-redundancy-modulated residency calibration brings SSD volume inside the GPU compute window *and* raises cross-layer `m=1` lookahead F1 from `65.3%` → `72.2%`.
3. **Speculative Batch-Union Free-Ride + Rank-0 Protection**: A single-threadgroup Metal kernel (`has_cold` fast-exit) amortizes committed cold expert fetches across all tokens in a speculative verify batch while protecting rank-0 and anchor tokens, preserving MTP acceptance (`4.05–5.69 tok/cycle`).

On a 192 GB Apple M2 Ultra, HotRoute accelerates production `omlx serve` + DSpark MTP from `20.7` → **`53.4 tok/s` mean (`75.4 tok/s` peak)** across 20 executable Python/Math/JSON tasks (**`19/20` vs `18/20` baseline**), cuts total NVMe reads **`13.8×` (`1,401 GB → 101.8 GB`)**, and accelerates **18.4k-token prefix-cached coding agent pure decode by `2.56×` (`21.07s → 8.22s`, `15.0 → 38.0 tok/s`)**.

## Section Structure
1. **Introduction**: The NVMe Bandwidth Wall under MTP Speculative Verification on UMA Workstations.
2. **Empirical Characterization** (Fig. 1):
   - Routing margin skew (`p50 = 0.196`)
   - 238× layer-wise KL sensitivity decay (`L01: 0.0761` vs `L39: 0.00032`)
   - Layer-wise predictability phase transition (`L00–L13` need rank-32 KL-distilled residual; `L22–L39` hit `77%–87%` zero-shot).
3. **HotRoute Method**:
   - Sec 3.1: Depth-Tapered Residency Calibration + Live Functional Redundancy $\max_{r\in R_L}\langle u_c, u_r\rangle$ (score-preserving bias-only formulation).
   - Sec 3.2: Fused Metal `hotroute_spec_batch_union` (2-stage Batch-Union Free-Ride, Rank-0 protection, `has_cold` fast-exit).
   - Sec 3.3: Co-Designed Multi-Horizon (`m=1, 2`) Lookahead Prefetcher conditioned on Head 1's effective bias.
4. **Evaluation** (Fig. 2, Fig. 3):
   - Full-vocab PPL/KL Pareto frontier vs. Uniform Delta & Lossless Head 2 ablations.
   - 20-Task Executable Suite (10 Python + 5 Math + 5 JSON) & 18.4k-token Coding Agent Turn on production `omlx serve`.
   - Hardware Telemetry: NVMe SSD wear reduction (`13.8×–15.9×`) and GPU power recovery (`6.8 W → 50.2 W`).
5. **Related Work**: Detailed positioning vs. `CECAR` (NeurIPS 2026), `Edge0` (`2609.18063`), `MoE-Spec` (`2602.16052`), `FlashMoE` (`2601.17063`), `PagedMoE` (`2611.03173`), `Cache-Aware Joint Router Adaptation` (`2609.04895`).
6. **Next Experiments Before Submission**:
   - Cross-architecture validation on late-2026 frontier MoE families: **Mistral 5** (`Nano` 95B / `Flash` 422B, 512E top-10 Shortcut MoE + 3-step MTP), **GLM-5.3-Flash** (320B KDA+DSA), and **Qwen4-35B-A3B** (consumer-Mac controlled offload with native MTP), plus a **1-bit quantization baseline** (`B1_ds_1bit_gguf`, Unsloth `UD-IQ1_S`).
   - Full pristine (zero-abliteration) `QualityBench` (`HumanEval` 164 + `GSM8K` + `NIAH` 8k–64k) and `SpeedBench` (`E0..E9`, `B1`) across short, 16k, 50k, and 96k cached contexts with per-token electricity/amortization economics.
   - Ablation isolating Head 2 v2 DirectLogitRes (`5120 -> 64 -> 384`, `71.3% -> 74.6%` surviving-miss F1; `+19.9%` on `L01->L02`, `+21.1%` on `L14->L15`, `+14.5%` on `L19->L20`), Rank-0 protection (`E7`), Batch-Union (`E6`), and combined Champion (`E8`).
