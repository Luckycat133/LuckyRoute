# Controlled-Variable 4-Bit Checkpoint Selection Table (`LuckyRoute` / `moe-hotroute`)

**Date**: December 24, 2026  
**Provenance**: Raw HF `config.json` / `model.safetensors.index.json` / `oq_imatrix_report.json`, local checkpoint inspection, and `oMLX` (`v0.8.6`–`v0.8.9`) source verification (`#49`, `#54`, `#60`, `#61`).  
**Companion Doc**: [EXPERIMENT_MASTER_PLAN.md](EXPERIMENT_MASTER_PLAN.md) (100% synchronized).

---

## 1. Locked Controlled 4-Bit Policy: Unified Official `oMLX oQ4e-mtp` (Option 1 ★)

Raw metadata auditing across 25+ checkpoints (`#49`, `#54`) proved two facts that settle checkpoint selection cleanly:

1. **Official `oMLX oQ4e-mtp` builds have ZERO routed-expert confounds**: Across every genuine Jundot `oQ4e-mtp` checkpoint (`Qwen4-35B-A3B`, `NemoChonk-Nano-95B`, `NemoChonk-Flash-422B`, `GLM-5.3-Flash`), **100% of routed experts across 100% of MoE layers are strictly uniform 4-bit** (zero per-layer bit-width drift) and **100% of router `gate.weight` tensors are unquantized `BF16`**. `oQ4e` only elevates the permanently resident non-expert **spine** (attention/shared/embed/MTP) to high precision — matching upstream-native `DeepSeek-V4.1` (`FP4` experts + `FP8` spine + `BF16` gate) and `Mistral 5` (`MXFP4` experts + `MXFP8` spine + `BF16` gate).
2. **Popular `"4bit"` community repos secretly fail basic controls**: `lmstudio-community/Qwen4` quantizes all 40 router gates to 8-bit; `unsloth/Qwen4`, `mbrown-uno/Qwen4`, and `mlx-community/GLM-5.3-Flash-4bit` silently bump routed `down_proj` to 5-bit; `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP` ships unpacked 37,152 per-expert tensors instead of stacked `switch_mlp`.

### The 4 Hidden Confounds We Control

| Confound | Failure Mode | Hard Invariant Enforced by `LuckyRoute` |
|---|---|---|
| **A. Routed-Expert Bit Drift / 5-Bit Projections** | Per-layer bit variation breaks Head 0 equal-slot RAM conservation (`∑ C_L = const`) & distorts depth-sensitivity decay; 5-bit `down_proj` bloats SSD reads `+8–12%`. | **100% uniform 4-bit** (`FP4`/`MXFP4 g32` native or `affine 4-bit g64`) across every MoE layer, **0 overrides**. |
| **B. Router `gate.weight` Quantization** | Quantized router weights add noise directly to routing margins (`p50 = 0.04–0.20`) for `<0.05%` RAM savings. | **100% unquantized `BF16`** (`has_scales=False`) on all backbone router gates. |
| **C. Native `MXFP4` vs. `Affine 4-Bit` & Spine Precision** | Re-quantizing native `FP4`/`MXFP4` experts causes double-quantization error; low-bit attention pollutes MoE routing KL. | Preserve native `FP4`/`MXFP4` verbatim; keep resident spine high-precision (`FP8`/`oQ4e` 8-bit). |
| **D. MTP Head, Stacked `switch_mlp`, & `oMLX` Schema** | Live speculative batch-union (`SpeedBench`) requires MTP + stacked `switch_mlp` + native `oMLX` loader (`oMLX v0.8.8+` ships native `NemoChonk Nano` MoE offload + NAX GDP decode!). | Standardize on official `oMLX oQ4e-mtp` builds across all non-DeepSeek models. |

---

## 2. Final Locked Model-by-Model Roster (`#49`, `#54`, `#60`, `#61`)

| Model Family (Arch / MoE) | Locked Exact Repo | Size (Disk) | Routed Experts | Gate | Spine | MTP? | `oMLX` Support | Rejected / Deferred & Why |
|---|---|---|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214**<br>*(40L, 384E/top-6, MLA+CSA2, Engram)* | **LOCAL** `deepseek-ai/DeepSeek-V4.1-Flash-1214` | **475.26 GiB** (510.3 GB) | **Uniform native `FP4`** (`ue8m0` `[32,32]`, 40/40L) | `BF16` (40/40) | Native **`FP8`** | **YES** (`2,401` DSpark keys) | **YES** (`v0.8.6+`, native offload+MTP) | Primary flagship (exact native Option 1). |
| **Qwen4-35B-A3B**<br>*(40L, 256E/top-8, Softmax, DeltaNet+PLE)* | **LOCAL** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` *(ONLY Qwen4 kept)* | **32.80 GiB** (`20.9 GiB` w/ SSD n-gram) | **Uniform `affine 4b g64`** (`switch_mlp`, 0 overrides) | `BF16` (40/40) | `8b g64` attn/HC/`embed_tokens`, `8b g128` shared, `6b g64` `lm_head`, `4b g32` ngram | **YES** (`76` keys) | **YES** (`v0.8.6+`, native offload+MTP+PLE) | **Reject**: `lmstudio` (8b quantized gates), `unsloth`/`mbrown-uno` (5b `down_proj`). *(`rapid-mlx/*-4bit-MTP` 29.6 GiB only if a reviewer later requests a 4b-spine control.)* |
| **Mistral-5-Nano (95B-A7B)**<br>*(72 sub / 28 MoE L, 512E/top-10, Shortcut MoE)* | **`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`** *(Replaces local `botdevhq` Lossless!)* | **54.46 GiB** (58.5 GB; saves `3.16 GiB`) | **Uniform native `MXFP4 g32`** (28/28L verbatim) | `BF16` (28/28) | `8b g64` spine; vision `BF16` | **YES** (`41` keys) | **YES** (`mistral_large5`, **native MoE offload + NAX GDP in `oMLX >= v0.8.8`!**) | **Replace** local `botdevhq/Mistral-5-Nano-95B-MLX-Lossless` (`57.62 GiB`, `nemochonk` non-oMLX schema; `#40` offline results archived). **Reject**: `dsif2012`/`sh0wie`/`TokenAI-zer` (all non-oMLX `nemochonk`). |
| **GLM-5.3-Flash (320B-A18B)**<br>*(45L / 42 MoE L, 288E/top-8, `glm5_next`)* | **`Jundot/GLM-5.3-Flash-oQ4e-mtp`** *(Official Jundot `oQe`, 50.4k dl ★)* | **173.62 GiB** (186.4 GB; **`>172 GiB` wired cap!**) | **Uniform `affine 4b g64`** (stacked `switch_mlp`, 0 overrides) | `BF16` (42/42) | Official refined `oQe` high-prec spine (`4.641 bpw`) | **YES** (`59` keys) | **YES** (`v0.8.6+`, **native `glm5_next` offload + MTP offload!**) | **Superseded**: `TensorFold/*-oQ4-MTP` (older pre-`oQe`). **Reject**: `mlx-community/*-4bit` (5b `down_proj` + unpacked), `TensorFold/*-4bit-MTP` (unpacked 37k tensors), `pipenetwork` (no MTP). |
| **Mistral-5-Flash (422B-A24B)** *(Optional Phase C)* | `mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp` | **226.23 GiB** (`197 GiB` live on `oMLX >= v0.8.8`) | **Uniform native `MXFP4 g32`** (36/36L verbatim) | `BF16` (36/36) | `8b g64` spine; vision `BF16` | **YES** (`40` keys) | **YES** (`mistral_large5` native) | **Reject**: `botdevhq/*-256GB` (3.5b trellis + pruned), `Xylolabs` (no MTP), `MrKingLollipop` (non-standard prefix), official raw `params.json` (no direct `oMLX` load). |
| **GLM-5.4 (754B `glm_loop`)** | **DEFERRED** *(wait for official `oMLX` `glm_loop` + `oQ4e`)* | — | — | — | — | No MTP in `nativ-community` | **NO** (`0` commits/PRs in `oMLX v0.8.9`) | `nativ-community/GLM-5.4-4bit` (`393.4 GiB`, no MTP, needs separate `mlx-vlm 0.8.6` venv) deferred to keep stack lean; `inferencerlabs` stuck at `12/101`. |
| **DS-V4.1 1-Bit Baseline (`B1`)** | **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ1_M`** *(downloading now `#61`)* | **233.21 GiB** (`130.21 GiB` active backbone + `103.00 GiB` SSD Engram) | 1-bit GGUF (`KLD 0.1033`, `Top-1 91.03%`) | Unquantized | `llama.cpp` GGUF | **NO** | `llama-server` | Switched directly from `UD-IQ1_S` (deleted; `UD-IQ1_M` cuts KLD `-36%` and still leaves **`~41.8 GiB`** wired headroom in M2 Ultra's `172 GiB` cap!). |
| **Kimi K3.2 / K3.1 Pro** | **EXCLUDED** (`#49`) | K3.1: `1.45 TiB` | — | — | — | NO | No offload / 0 hits | K3.2 closed-weight; K3.1 clean (`1.45 TiB`) exceeds disk + no MTP/offload; `REAP80` (`322 GB`) prunes 80% experts & quantizes gates to 4-bit. |

---

## 3. Disposition of Already-Local Checkpoints (`/Volumes/Models/omlx-models/`)

1. **`DeepSeek-V4.1-Flash-1214` (`475.26 GiB`)**: **KEEP** — 0 violations, primary flagship.
2. **`Qwen4-35B-A3B-oQ4e-mtp` (`32.80 GiB`)**: **KEEP (ONLY Qwen4 needed)** — verified 0 routed-expert overrides across 40/40 layers, `BF16` gates, `embed_tokens=8b g64` / `lm_head=6b g64`, native `oMLX` offload+MTP+PLE.
3. **`Mistral-5-Nano-95B-MLX-Lossless` (`57.62 GiB`)**: **REPLACE WITH `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (`54.46 GiB`)** — offline `#40` generalization artifacts (`gen_Mistral-5-Nano-95B-MLX-Lossless*.json`) are already saved and 100% valid; replacing the `nemochonk`-schema directory with official `oQ4e-mtp` saves `3.16 GiB`, aligns 100% with the `oQ4e-mtp` roster, and unlocks native `oMLX v0.8.8/v0.8.9` Nano MoE expert offload + NAX GDP decode on M5 Pro 64 GB!

---

## 4. Do-Not-Download Blacklist (`#49`)

- `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` (8-bit quantized router gates — **Confound B**).
- `unsloth/Qwen4-35B-A3B-MLX-4bit`, `mbrown-uno/Qwen4-35B-A3B-MLX-4bit-mtp`, `mlx-community/GLM-5.3-Flash-4bit` (hidden 5-bit routed `down_proj` — **Confound A**).
- `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP` (unpacked `37,152` per-expert tensors — **Confound D**).
- `inferencerlabs/GLM-5.4-MLX-Q4` (stalled `12/101` shards).
- `botdevhq/Mistral-5-Flash-422B-MLX-256GB` (3.5 bpw trellis + 16.76% pruned — **Confound A**).
- `pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q4` (80% pruned experts + 4-bit quantized gates — **Confound A + B**).
