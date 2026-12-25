# `LuckyRoute` (`moe-hotroute`) Experiment Master Plan & Technical Strategy

**Date**: December 24, 2026  
**Status**: Final locked plan grounded in live Dec 24, 2026 HF / OpenRouter / Apple Silicon / arXiv audits (`#38`, `#49`, `#54`, `#60`), lean CLI audit (`#39`, `#62`), user decisions (`#37`, `#58`, `#61`), and verified M2 Ultra telemetry (`#29`, `#40`, `benchmarks/results/joint_breakthrough_report.json`, `artifacts/generalization/*.json`).  
**Companion Doc**: [QUANTIZATION_SELECTION_TABLE.md](QUANTIZATION_SELECTION_TABLE.md) (raw `config.json` audit & blacklist, 100% synchronized).

---

## Executive Decision Summary

| # | Decision Area | Locked Choice | Provenance |
|---|---|---|---|
| **1** | **Method Name & Title** | **`LuckyRoute`** (*LuckyRoute: Sensitivity-Aware Joint Capacity, Routing, and Lookahead Prefetch Co-Design for SSD-Offloaded MoE LLMs*). **0 collisions** across arXiv, OpenAlex, and AI/MoE GitHub (`#60`). Backups: `HotRoute`, `SensRoute`. (`CacheRoute`/`SpecRoute` killed.) | `#38`, `#58`, `#60` |
| **2** | **Hardware Matrix** | **M2 Ultra 192 GB** (`800 GB/s`, `172 GiB` wired cap) + **M5 Pro 64 GB Mac mini** (`307 GB/s`, per-core **NAX**, `48 GiB` default / `56 GiB` `sysctl` cap). Running `NemoChonk-Nano-95B-oQ4e-mtp` (`54.46 GiB`) on M5 Pro 64 GB with **`oMLX >= v0.8.8`** (native Nano MoE offload + NAX GDP!) is a **100% genuine physical SSD-offload testbed** (`65%–75%` res). | `#38`, `#40`, `#54` |
| **3** | **Unified 4-Bit Roster & 1-Bit Baseline** | Standardize on **official `oMLX oQ4e-mtp`** (verified **0 routed-expert overrides** + `BF16` gates `#49`, `#54`): local `DeepSeek-V4.1-Flash-1214` (475.3 GiB), local `Qwen4-35B-A3B-oQ4e-mtp` (32.8 GiB — ONLY Qwen4 needed), `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (54.5 GiB, replaces local `botdevhq` Lossless), **`Jundot/GLM-5.3-Flash-oQ4e-mtp`** (`173.6 GiB > 172 GiB` wired cap = physical offload!). Defer `GLM-5.4` until `oMLX` adds `glm_loop` + `oQ4e`. Exclude Kimi K3.2/K3.1. **DS 1-bit baseline (`B1`)**: **`UD-IQ1_M`** ONLY (`233.2 GiB` total, `130.2 GiB` active backbone, downloading now `#61`). | `#49`, `#54`, `#60`, `#61` |
| **4** | **Cross-Model Kernel Isolation** | **Two-Tier Protocol**: Tier 1 freezes each model's stock engine kernels (ZERO bespoke non-DeepSeek kernels!) and toggles ONLY `LuckyRoute` (`OFF` vs `ON`), reporting within-model deltas. Tier 2 cleanly separates Stock oMLX (`9.6`) → R10 lossless kernels (`17.2–20.7`) → `LuckyRoute` Head 2 / Head 1 / Head 0 (`51.5–60.2 tok/s`) on DeepSeek-V4.1. | `#29`, `harness_common.py` |
| **5** | **Local vs. Cloud Economics** | Direct 3-column table (**Input Uncached \| Cache Read \| Output** per 1M tokens). Buying a ¥45k M2 Ultra *only* for Flash API loses on $/token (`¥6.44–8.89` 24/7, `¥30–42` @ 20% util vs OpenRouter `¥0.72–2.16` out). Local + `LuckyRoute` wins decisively on **sunk-cost marginal (`¥0.09–0.14` in \| `≈¥0.00` cache \| `¥0.50–0.68` out)**, flagship 754B tiers (`GLM-5.4` `¥8/¥2/¥28`), `:tee` privacy parity, offline/unthrottled control, and `4.8×–13.8×` SSD wear reduction. | `#38`, `#42`, `server.log`, `harness_common.py` |
| **6** | **Human / AI / Cheap Batch Workflow** | **Human**: M5 Pro setup, downloads/`sudo`, demo video, final sign-off. **Antigravity Swarm**: Gemini Neon only (NEVER Antigravity Claude `#37`). **External Lean Batch (`crouter` 1-liners, zero heavy wrappers `#61`, `#62`)**: OpenRouter **`z-ai/glm-5.3:free`** (`$0/$0`, open tasks only) + MiniMax **`DeepSeek-Flash`** (CST off-peak `12–14, 18–09 & weekends`). | `#37`, `#60`, `#61`, `#62` |

---

## 0. Verified Local Baseline Numbers (`DeepSeek-V4.1`, `Qwen4-35B`, & `Mistral-5-Nano`)

- **DeepSeek-V4.1-Flash-1214 (475.26 GiB on M2 Ultra 192 GB, `iogpu.wired_limit_mb=176128` ≈ `172 GiB` wired cap, `0.50` res = `7,680` slots = `128.87 GiB` MoE RAM, pristine zero-steering)**:
  - **20-Task Executable Suite + 18.4k Context (`README.md`)**: `off` (R10 baseline) `18/20`, `20.73 tok/s` (`25.7` peak), `1,401.4 GB` SSD, `6.8 W` GPU, 18.4k pure decode `15.0 tok/s` (`21.07s`) → `taper_fast_bu_rp` **`19/20`**, **`53.38 tok/s`** (`75.4` peak, `2.58×`), `101.8 GB` SSD (**`-13.8×`**), `50.2 W` GPU, 18.4k decode **`38.0 tok/s`** (`8.22s`, **`2.56×`**, MTP `4.05 tok/cyc`).
  - **Joint Co-Design (`Head 0` Capacity + `Head 1` Routing/BU+RP + `Head 2 v2` DirectLogitRes, exact `sum=7,680` zero extra RAM, `benchmarks/results/joint_breakthrough_report.json`)**:
    - `E8_champ_ref` (MoE-CORE v2 + `taper_fast_bu_rp`): 18k `48.8 tok/s` (`27.5 GB`), 52.4k `40.5–46.6 tok/s`, 10-req total `23,513` misses (`431.7 GB`).
    - `E10_joint_fast_v2` (**Production Default ★**): 4/5 guards, 18k **`55.9 tok/s`** (`99.3%` hit, `8.4 GB`), 52.4k **`43.4–44.6 tok/s`** (`99.5%`, `6.8–7.8 GB`), 10-req total `5,685` misses (`104.4 GB`, **`-75.8%`** vs E8).
    - `E11_joint_turbo_v2` (**Extreme Speed**): 18k **`60.2 tok/s`** (`6.04 tok/cyc`, `99.5%`, `5.9 GB`), 52.4k **`44.3–51.5 tok/s`** (`99.6–99.7%`, `4.7–5.0 GB`), 10-req total `4,572–4,922` misses (`83.9–90.4 GB`, **`-79.1%`** vs E8). 40L profile (`v41_profile_e11_joint_turbo.json`): misses/cycle `11.18 → 5.69 (-49.1%)`, I/O stall `29.49 → 16.03 ms/cycle`, zero-miss layers `79.6% → 87.9%`.
  - **Quality Priority #1**: Run full pristine **`QualityBench`** (`HumanEval` 164 + `GSM8K` + `NIAH` 8k–64k) across `E0_stock`, `E4_hr_bal`, `E10_joint_fast_v2`, `E11_joint_turbo_v2`, and `B1 (UD-IQ1_M)` to replace the 5-prompt quick guards (`3/5`–`4/5` @ `max_tokens=420`).
- **Cross-Architecture Proofs Confirmed Across 3 Distinct 2026 MoE Families**:
  1. **`DeepSeek-V4.1`** (`384E/top-6`, `sqrtsoftplus`, MLA): **`238×`** max/min KL decay, margin `p50=0.196`.
  2. **`Qwen4-35B-A3B-oQ4e-mtp`** (`256E/top-8`, `Softmax`, DeltaNet+PLE, `gen_Qwen4-35B-A3B-oQ4e-mtp.json`): **`98.47×`** max/min KL decay (`7.53×` shallow/deep), `p50=0.1328`, `taper_bal_red` cuts **`-61.3%`** misses @ `KL=0.0383`, `PPL=+0.48%`.
  3. **`Mistral-5-Nano-95B`** (`512E/top-10`, `Norm-Sigmoid`, Shortcut Latent MoE, `#40`, `gen_Mistral-5-Nano-95B-MLX-Lossless*.json`):
     - `r=0.48`: **`44.98×`** max/min KL decay (`12.06×` shallow/deep), `10.3×` margin skew, `taper_bal_red` `-63.2%` misses @ lowest `KL=0.01389` (`Top-1=93.73%`, beating `uniform_mid` `Top-1=90.98%` / `KL=0.01501` at `miss_red=83.2%`), `Head 2 v2` `+9.56%` F1 on hard `L14→L15`.
     - `r=0.72` (**exact M5 Pro 64 GB physical residency**): **`108.86×`** max/min KL decay (`21.83×` shallow/deep), **`taper_fast_red` cuts `-63.1%` misses (`96.2% → 98.6%` RAM hit!) @ `KL=0.0037` (nearly 2× lower than uniform `0.0068`), `Top-1=97.3%`, `Top-5=100.0%`, `PPL=-0.73%`**, `Head 2 v2` `+9.7%` F1 (`L14→L15`) & `+5.0%` (`L26→L27`).

---

## 1. Dual-Hardware Matrix (M2 Ultra 192 GB + M5 Pro 64 GB Mac mini)

### 1.1 Verified Hardware Envelopes (`#38`, `#54`)

| Spec | **M2 Ultra Mac Studio (192 GB)** | **M5 Pro Mac mini (64 GB)** | Role |
|---|---|---|---|
| **UMA / Bandwidth** | `192 GB` / **`800 GB/s`** | `64 GB` / **`307 GB/s`** (LPDDR5X-9600) | Flagship 173–475 GiB offload vs. prosumer 54.5 GiB offload |
| **GPU & Matrix Engine** | 60/76-core G14 (no NAX) | 16/20-core GPU + **per-core `NAX`** (Metal 4 Tensor APIs → **3.3×–4.1× faster prefill vs M4**; decode stays bandwidth-bound) | 2nd Apple Silicon gen; `oMLX >= v0.8.8` ships native Nano offload + compiled NAX GDP decode (`#6717`, `#6753`, `#6776`) |
| **Wired GPU Cap** | Tuned **`176,128 MB` (~172 GiB)** | Default **~48 GiB (75%)**; `sysctl` **`57,344 MB` (~56 GiB)** | Both machines hit real physical offload without simulation |
| **Active System Power** | `135–180 W` | `~45–65 W` | Measured via `IOReport`/`AppleSMC` |

### 1.2 Why `Mistral-5-Nano` on M5 Pro 64 GB Is a **Genuine Physical SSD-Offload Testbed**
- `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (`54.46 GiB` disk, verbatim `MXFP4 g32` experts) exceeds macOS's **`48 GiB`** default wired cap by `+6.5 GiB`, and even with `sudo sysctl iogpu.wired_limit_mb=57344` (`56 GiB`) leaves `< 1.5 GiB` for KV cache, 32 Mamba2-GDP states, 8 DSA indexers, and 3-step MTP — causing immediate OOM/swap thrash on real prompts.
- Offloading `25%–35%` of cold experts (**`resident = 0.65–0.75`**) brings static wired weights to `~37–42 GiB` (cleanly under even the default `48 GiB` cap, leaving `14–19 GiB` KV headroom at `56 GiB` `sysctl`). Our `#40` `r=0.72` pre-validation already proves `98.6%` RAM hit rate at `KL=0.0037` and `Top-5=100%`.

### 1.3 Locked Hardware × Model Assignment & Disk Budget (`/Volumes/Models` = `770 GiB` free + `58 GiB` freed replacing local Nano Lossless = `~828 GiB` available)

| Model (Official `oMLX oQ4e-mtp` Roster `#54`) | Disk Size | Target Machine | Offload Regime | Status / Disk Plan |
|---|---|---|---|---|
| **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** | `475.26 GiB` | **M2 Ultra 192 GB** | **Physical Offload** (`0.50` res, native `oMLX`) | Local (keep) |
| **`Jundot/GLM-5.3-Flash-oQ4e-mtp`** (`glm5_next`, 288E/top-8, MTP) | `173.62 GiB` | **M2 Ultra 192 GB** | **Physical Offload** (`173.6 > 172 GiB` cap! Native `oMLX` offload+MTP) | Download Phase A (`+173.6 GiB`) |
| **`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`** (`qwen4_moe`, 256E/top-8, MTP) | `32.80 GiB` | **M2 Ultra 192 GB** | Controlled Offload (`0.35/0.48` res, native `oMLX` offload+MTP+PLE) | Local (keep — ONLY Qwen4 needed) |
| **`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`** (`mistral_large5`, 512E/top-10, MTP) | `54.46 GiB` | **M5 Pro 64 GB Mac mini** | **Physical Offload** (`0.65–0.75` res, native **`oMLX >= v0.8.8`** Nano offload + NAX!) | Replaces local `botdevhq` Lossless (`57.6 GiB` → frees `57.6 GiB` on M2 Ultra; pull `54.5 GiB` onto M5 Pro) |
| **`unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ1_M`** (`B1`) | `233.21 GiB` (`130.2 GiB` backbone + `103.0 GiB` SSD Engram) | **M2 Ultra 192 GB** | **Fits-in-RAM Backbone** (`~41.8 GiB` wired headroom in `172 GiB` cap!) | Downloading now (`#61`; partial `UD-IQ1_S` deleted) |
| **`mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp`** | `226.23 GiB` (`197 GiB` live on `oMLX >= v0.8.8`) | **M2 Ultra 192 GB** | **Physical Offload** (`~0.65–0.70` res) | Optional Phase C (fits in remaining `>420 GiB` free!) |
| **`GLM-5.4` (754B `glm_loop`)** | — | — | **DEFERRED** until `oMLX` ships `glm_loop` + `oQ4e` (`0` PRs as of `v0.8.9` `#54`) | Revisit if `oMLX` ships before camera-ready |

> **Zero Disk Rotation Needed**: `UD-IQ1_M` (`233.2 GiB`) + `Jundot/GLM-5.3-Flash-oQ4e-mtp` (`173.6 GiB`) = `406.8 GiB` out of `~828 GiB` available → **`> 420 GiB` stays free** on `/Volumes/Models`!

---

## 2. Controlled Quantization Summary

*(Full 25-repo raw `config.json` audit & rejected blacklist in [QUANTIZATION_SELECTION_TABLE.md](QUANTIZATION_SELECTION_TABLE.md).)*

1. **Unified Official `oMLX oQ4e-mtp` Standard**: Every target model uses **100% uniform 4-bit routed experts** (0 per-layer bit overrides — preserving Head 0 exact RAM conservation & unconfounded depth sensitivity), **100% unquantized `BF16` router gates**, **high-precision resident spine** (`FP8`/`oQ4e`), **stacked `switch_mlp`**, and **native MTP**.
2. **Single Strong 1-Bit Baseline (`B1 = UD-IQ1_M`)**: Switched directly from `UD-IQ1_S` (`KLD 0.1609`) to **`UD-IQ1_M`** (`250.40 GB` / `233.21 GiB` across 5 shards: shards 1–4 = **`139.81 GB` / `130.21 GiB`** active backbone fitting cleanly in M2 Ultra's `172 GiB` wired cap with `~41.8 GiB` headroom; shard 5 = `110.60 GB` / `103.00 GiB` SSD-streamed `IQ4_NL` Engram; `KLD 0.1033`, `Top-1 91.03%`). Even against `UD-IQ1_M`, `LuckyRoute Balanced` on lossless FP4/FP8 achieves **`KL=0.0847`, `Top-1=91.7%`**, zero base-weight destruction, runtime `0.0 ULP` toggle, and native DSpark MTP.

---

## 3. Cross-Model Operator/Kernel Isolation Strategy

> **User Question**: *"不同模型间的算子优化到底留不留——毕竟架构都不一样，变量太多了吧？"*

**Answer**: **NEVER mix bespoke per-model engine kernels into cross-architecture comparisons.** Enforce a strict **Two-Tier Controlled-Variable Protocol**:

- **Tier 1 — Within-Model Fixed-Engine Paired A/B (All 4 Live Architectures)**:
  - Each model (`DeepSeek-V4.1`, `Qwen4-35B`, `Mistral-5-Nano`, `GLM-5.3-Flash`) runs `Baseline` vs. `LuckyRoute` on the **exact same fixed `oMLX` engine, attention/DeltaNet/GDP/KDA kernels, quantization, and RAM slot budget**.
  - **ZERO custom non-DeepSeek attention/FFN kernels.** The ONLY toggled code is `LuckyRoute`'s 3-head module (including the templated, model-agnostic `hotroute_spec_batch_union(NE, TOPK)` router kernel).
  - Report strictly **within-model paired deltas** (`Speedup ×`, `SSD Read Reduction ×`, `Miss Reduction %`, `KL / PPL / Pass@1 Delta`, `Depth-Sensitivity Decay Ratio`).
- **Tier 2 — Dedicated Kernel-vs-Algorithm Waterfall (`DeepSeek-V4.1-Flash-1214` Only)**:

| Stage | Configuration | Speed (`tok/s`) | Incremental Gain | Parity / Quality |
|---|---|---:|---:|---|
| **`S0`** | Stock upstream `oMLX 0.8.6` (`0.45` res, `#29`) | **`9.6`** (cold avg) | `1.00×` | Exact reference |
| **`S1`** (`E0_stock`) | + Lossless R10 Engine Kernels (`0.50` res, Engram `F_NOCACHE=48`, O(log N) heap, `hc_post`, SAM tail) | **`17.2–20.7`** (`15.0` @ 18k) | **`~1.8×–2.1×`** *(engine)* | **100% SHA256 exact** (`#29`) |
| **`S2`** (`E1_head2_lossless`) | + `LuckyRoute` **Head 2 v2** (`DirectLogitRes` `m=1,2`) | **`~27.7`** (`nb=5`); `-21%–25%` misses | **`1.44×`** *(alg, 0 ULP)* | **`0.0 ULP` exact** |
| **`S3`** (`E8_hr_fast_bu_rp`) | + `LuckyRoute` **Head 1** (Depth-Tapered Redundancy + Metal BU+RP) | **`38.0–53.4`** (`48.8` @ 18k) | **`2.25×–2.58×`** vs `S1` | `19/20` vs `18/20`; `KL 0.064–0.142` |
| **`S4`** (`E10` / `E11`) | + `LuckyRoute` **Head 0** (Sensitivity-Aware Capacity, exact `sum=7,680`) | **`44.3–60.2`** (`55.9–60.2` @ 18k; `43.4–51.5` @ 52.4k) | **`2.6×–3.1×`** vs `S1` (**`~5.5×–6.3×`** vs `S0`) | `-75.8%–79.1%` misses even vs `S3` |

*(Plus one `S0 + LuckyRoute` toggle check with `OMLX_V41_OFFLOAD_OPT=0` to prove `LuckyRoute` delivers its full algorithmic speedup independently of R10 kernels.)*

---

## 4. Direct Local vs. Live Dec 2026 Cloud Token Cost Comparison

### 4.1 Direct 3-Column Price Table (`Input (Uncached)` | `Input (Cache Read)` | `Output`, per 1M Tokens)

Local M2 Ultra accounting (`harness_common.py`: `¥45,000` over 4 yrs = `¥1.284/hr`, `¥0.60/kWh`, `90%` PSU; FX `1 USD ≈ ¥7.20 CNY` where cloud publishes USD-only):
- **Measured Local Prefill (`server.log`)**: `17,976 tok / 76.46s = 235.1 tok/s` to `38,925 tok / 123.36s = 315.5 tok/s` → **`0.88–1.18 hrs/1M input tok`** (`155–180 W`).
- **Measured Local Prefix-Cache Restore (`server.log`)**: `0.84–2.52 ms` lookup + `12.9–67.4 ms` paged SSD reconstruct for `18k–52.4k` tokens (`~0.8–1.5M tok/s`) → **`≈ ¥0.00 / 1M`** (`< ¥0.0005` 24/7).
- **Measured Local Decode (`joint_breakthrough_report.json` + prof run)**: `43.4–60.2 tok/s` (`43.4–51.5` @ 52.4k, `60.2` @ 18k → **`4.61–6.40 hrs/1M output tok`**, `139–167 W`).

| Deployment / Provider (Live Dec 24, 2026 `#38`, `#42`, `#60`) | **Input (Uncached) / 1M** | **Input (Cache Read) / 1M** | **Output / 1M** | Notes |
|---|---:|---:|---:|---|
| **Local M2 Ultra + `LuckyRoute` — Marginal Electricity (Sunk HW)** | **`¥0.09–¥0.14`** (`$0.013–$0.020`) | **`≈ ¥0.00`** (`$0.000`) | **`¥0.50–¥0.68`** (`$0.069–$0.095`) | Measured `235–316` in / `43.4–60.2` out; 100% private |
| **Local M2 Ultra + `LuckyRoute` — 24/7 (100% Util) 4-Yr Amortized** | **`¥1.22–¥1.66`** (`$0.17–$0.23`) | **`≈ ¥0.00`** (`< ¥0.0005`) | **`¥6.44–¥8.89`** (`$0.89–$1.23`) | `¥7.42–¥8.89` @ 52.4k; `¥6.44` @ 18k `60.2 tok/s` |
| **Local M2 Ultra + `LuckyRoute` — Realistic 20% Desk Util (4.8h/day)** | **`¥5.74–¥7.73`** (`$0.80–$1.07`) | **`≈ ¥0.00`** (`< ¥0.002`) | **`¥30.1–¥41.8`** (`$4.19–$5.80`) | `¥35.1–¥41.8` @ 52.4k; loses to Flash API if bought *only* for tokens |
| **Local M2 Ultra + Stock oMLX (NO `LuckyRoute`, `15.0–20.7 tok/s`)** | `¥1.22–¥1.66` *(24/7)* | `≈ ¥0.00` | Elec `¥0.98–¥1.36` \| 24/7 **`¥18.2–¥25.1`** | Unusable latency + `4.8×–13.8×` heavier SSD wear |
| **Local M5 Pro 64 GB (`~¥20k`, `~55 W`, `Mistral-5-Nano`, proj. `200` in / `40` out)** | Elec `~¥0.05` \| 24/7 `~¥0.84` | **`≈ ¥0.00`** | Elec `~¥0.25` \| 24/7 **`~¥4.22`** *(20%: `~¥20.1`)* | Projected NAX prefill + physical SSD offload |
| **OpenRouter `z-ai/glm-5.3:free`** (`Decart fp4`) | **`$0.00` (`¥0.00`)** | `N/A` | **`$0.00` (`¥0.00`)** | 20 RPM, 50/1k RPD; **no ZDR** (open tasks only) |
| **OpenRouter `deepseek/deepseek-v4.1-flash-1214`** (`PrimaLabs mxfp4`) | **`$0.02` (`¥0.14`)** | **`$0.018` (`¥0.13`)** | **`$0.10` (`¥0.72`)** | Cheapest non-ZDR host; note high cache-read rate! |
| **OpenRouter `deepseek/deepseek-v4.1-flash-1214`** (`ModelRun` / `Fireworks`) | **`$0.035–$0.0375` (`¥0.25–¥0.27`)** | **`$0.001 / $0.000`** (`¥0.007 / ¥0`) | **`$0.22–$0.30` (`¥1.58–¥2.16`)** | Cheapest low-cache cloud hosts |
| **DeepSeek Official `deepseek-flash` & MiniMax `DeepSeek-Flash`** *(Off-Peak / Peak)* | **`¥1.00 / ¥2.00`** (`$0.15 / $0.30`) | **`¥0.02 / ¥0.04`** (`$0.003 / $0.006`) | **`¥4.00 / ¥8.00`** (`$0.60 / $1.20`) | Peak = Mon–Fri `09–12, 14–18` CST |
| **OpenRouter `deepseek/deepseek-v4.1-flash-1214:tee`** *(Confidential TEE)* | **`$0.21` (`¥1.51`)** | **`$0.0021` (`¥0.015`)** | **`$1.10` (`¥7.92`)** | Closest cloud privacy tier — matches our 24/7 local cost! |
| **GLM-5.3-Flash** *(Official / OpenRouter)* | **`¥0.80` (`$0.15`)** / OR **`$0.075` (`¥0.54`)** | **`¥0.23` (`$0.03`)** / OR **`$0.015` (`¥0.11`)** | **`¥2.80` (`$0.50`)** / OR **`$0.25` (`¥1.80`)** | Official BigModel / Z.ai vs live OR |
| **Mistral 5 Flash** *(OR `zdr` / Official)* | **`$0.105 / $0.21` (`¥0.76 / ¥1.51`)** | **`$0.0125 / $0.025` (`¥0.09 / ¥0.18`)** | **`$0.30 / $0.60` (`¥2.16 / ¥4.32`)** | Official `mistral.ai` / OR `zdr` (`contributor` `$0.084/$0.010/$0.24`) |
| **Mistral 5 Nano** *(OR `zdr` / Official)* | **`$0.0525 / $0.105` (`¥0.38 / ¥0.76`)** | **`$0.005 / $0.0125` (`¥0.04 / ¥0.09`)** | **`$0.15 / $0.30` (`¥1.08 / ¥2.16`)** | Official `mistral.ai` / OR `zdr` |
| **GLM-5.4 Official (754B Flagship — BigModel / Z.ai)** | **`¥8.00`** (`$1.40`) | **`¥2.00`** (`$0.26`) | **`¥28.00`** (`$4.40`) | OR min: `BaseTen` `$1.40/$0.18/$4.40`, `Nex AGI` `$1.19/$0.221/$3.74` |
| **Qwen4-35B-A3B** *(OpenRouter)* | **`$0.02` (`¥0.14`)** | `N/A` | **`$0.15` (`¥1.08`)** | Live OR |

### 4.2 Brutally Honest Verdict
- **Where Cloud Wins**: Do **NOT** buy a ¥45,000 M2 Ultra *strictly* to save money on casual `DeepSeek-V4.1-Flash` API usage. At realistic 20% desk utilization (`¥5.74–7.73` in / `¥30.1–41.8` out), new local hardware is **`14×–26×` more expensive on output (and `21×–31×` on uncached input)** than OpenRouter `ModelRun`/`Fireworks` (`¥0.25–0.27` in / `¥1.58–2.16` out).
- **Where Local + `LuckyRoute` Creates Undeniable Value**:
  1. **Sunk-Cost Workstation Marginal (`¥0.09–0.14` in \| `≈¥0.00` cache \| `¥0.50–0.68` out)**: If you already own the Mac, marginal local cost beats DeepSeek Official Peak by **`11.8×–16×`** on output and **`14×–22×`** on uncached input, beats `ModelRun`/`Fireworks` by **`2.3×–4.3×`** on output, and even undercuts OpenRouter's cheapest `PrimaLabs` (`¥0.72` out, `¥0.13` cache)!
  2. **Heavy Long-Context Loops (`≈ ¥0.00` Cache Read)**: On 50k–200k repo loops where cache reads are 50× output volume, even `$0.018` (`PrimaLabs`) adds **`¥6.48/1M` (`$0.90`)** output and `GLM-5.4`'s `¥2.00` cache adds **`¥100/1M`** output — locally, prefix-cache restore is **effectively free**.
  3. **Confidential `:tee` Parity & 754B Flagship Tier**: 24/7 amortized local (`¥1.22–1.66` in / `¥6.44–8.89` out) already matches OpenRouter `:tee` (`¥1.51` in / `¥7.92` out) with true air-gapped privacy, and beats flagship `GLM-5.4` (`¥8/¥2/¥28`) by **`3.1×–4.3×` on output (`4.8×–6.6×` on input)** even including full depreciation.
  4. **Unthrottled Offline Sovereignty & `4.8×–13.8×` SSD Wear Reduction**: Zero rate limits, zero silent provider quant swaps, and an order-of-magnitude reduction in soldered-NVMe wear (`1,401 → 101.8 GB` across 20 tasks; `431.7 → 84–104 GB` vs prior `E8`).
  5. **Scientific Contribution**: `LuckyRoute` is a general systems law & 3-head co-design applicable to consumer UMA, edge appliances, and PCIe/NVMe-offloaded enterprise clusters — NOT an anti-cloud pitch.

---

## 5. Technique Name, Paper Title & 3-Head Taxonomy (`#60`)

- **Primary Name (Locked)**: **`LuckyRoute`** *(0 arXiv, 0 OpenAlex, 0 MoE/LLM/systems GitHub collisions `#60`)*.
- **Primary Paper Title**:
  > ***LuckyRoute: Sensitivity-Aware Joint Capacity, Routing, and Lookahead Prefetch Co-Design for SSD-Offloaded MoE LLMs***
- **Systems-Venue Alternative Subtitle** (MLSys / OSDI / SOSP / ASPLOS):
  > ***LuckyRoute: Breaking the NVMe Bandwidth Wall for SSD-Offloaded MoE LLMs via Joint Capacity–Routing–Prefetch Co-Design***
- **Conflict-Free Backups**: **`HotRoute`** (current repo name `moe-hotroute`) & **`SensRoute`**. *(Hard collisions `CacheRoute` `arXiv:2608.19677` & `SpecRoute` `arXiv:2612.00644` permanently excluded.)*
- **3-Head Co-Design Taxonomy**:
  - **Head 0 (Sensitivity-Aware Capacity Allocator)**: Reallocates fixed resident slots (`∑ C_L = const`, zero extra RAM) from ultra-insensitive deep layers to sensitive shallow/mid layers.
  - **Head 1 (Depth-Tapered Redundancy & Speculative Batch-Union Router)**: Single-threadgroup fused Metal kernel (`hotroute_spec_batch_union`, `has_cold` fast-exit) combining KL-tapered penalties, live functional redundancy `max_{r ∈ R_L} ⟨u_c, u_r⟩`, Rank-0/anchor protection, and zero-cost batch-union free-riding.
  - **Head 2 (Co-Designed `DirectLogitRes` Multi-Horizon Prefetcher)**: `28.5 MB` (`5120 → 64 → NE`) residual lookahead (`m=1, 2`) conditioned on Head 1's effective routing bias.

---

## 6. Lean Human–AI Division of Labor & External Batch Commands (`#37`, `#61`, `#62`)

> **Policy (`#37`, `#61`)**: Native Antigravity Swarm stays strictly on **Gemini Neon** (NEVER Antigravity Claude models). External batch processing uses **`claude-subagent` (`v0.6.4`) + `crouter` (`v0.8.7`) 1-liners** preserving native Claude Code defaults — NO unrequested `--bare`/`--ephemeral`/`--effort`/`--tools ""` flag bloat, NO custom wrapper scripts.

| Tier | Actor | Scope |
|---|---|---|
| **Human (PI)** | User | M5 Pro 64 GB setup/SSH + `oMLX >= v0.8.8` upgrade, download/`sudo` approvals, demo video, final scientific & submission sign-off. |
| **Antigravity Swarm** | **Gemini Neon** Coordinator + Workers | Experiment design, live HF/web verification, MLX/oMLX hooks & benchmarks (M2 Ultra + SSH M5 Pro), figures, adversarial `@verifier` audits. |
| **External Cheap Batch** | Local **`claude-subagent` v0.6.4** (`crouter` v0.8.7) | Bulk LLM-as-judge grading (`HumanEval`/`GSM8K`/`NIAH`), literature tagging, BibTeX/LaTeX table polishing, read-only doc reviews. |

### Verified 1-Liner Dispatch Commands (`claude-subagent --dry-run` Verified)

```sh
# 1) OpenRouter FREE route (z-ai/glm-5.3:free — $0/$0, open tasks only)
claude-subagent --provider openrouter -m z-ai/glm-5.3:free "你的任务"

# 2) MiniMax DeepSeek-Flash (off-peak only: avoid Mon-Fri 09:00-12:00 & 14:00-18:00 CST)
claude-subagent --provider minimax -m DeepSeek-Flash "你的任务"

# 3) Saved default route (currently crouter / gemini-web / gemini-4-neon)
claude-subagent "你的任务"
```
*(Add `-C /Users/Shared/projects/moe-hotroute` when invoked outside the repo, `-R` for read-only reviews, or `-w` for isolated worktree edits. `claude-subagent` automatically injects `crouter <provider> --once --model <m>`, preserves native Claude Code defaults, and tracks `#1` sessions. Paid fallback if `:free` hits 429: `-m deepseek/deepseek-v4.1-flash-1214`.)*

### Real-Time User Inspection Commands
```sh
# Check latest benchmark summaries, zero steering flag, & SHA-256 code fingerprints
jq '.results | to_entries[] | {key, summary: .value.summary, steer: .value.manifest.abliteration_steer_enabled}' \
  /Users/Shared/projects/moe-hotroute/benchmarks/results/joint_breakthrough_report.json

# Watch live MTP / MoE hit-rate / SSD-read telemetry
tail -f /Users/jack/.omlx/logs/server.log | grep -E "MTP\[|MoE offload:|Chat completion:"

# Confirm darkbloom & RAM stay clean after every run
darkbloom status && memory_pressure | tail -n 3
```

---

## 7. Lean Execution Roadmap

| Phase | Owner | Concrete Deliverable & Acceptance Gate |
|---|---|---|
| **P0 (DONE ✅ `#40`)** | `@gen-runner` + `@verifier` | `Mistral-5-Nano` `generalize_eval` at `0.48` (`44.98×`) & `0.72` M5 Pro sim (`108.86×`, `98.6%` hit @ `KL=0.0037`, `Top-5=100%`), `tests/test_hotroute.py` 7/7 pass, `darkbloom` healthy. |
| **P1 (Next — M2 Ultra)** | Swarm | 1. Once `UD-IQ1_M` finishes downloading (`#61`), run **Pristine `QualityBench`** (`HumanEval` 164 + `GSM8K` + `NIAH` 8k–64k) + `SpeedBench` on `E0_stock`, `E4_hr_bal`, `E10_joint_fast_v2`, `E11_joint_turbo_v2`, `B1 (UD-IQ1_M)`, plus `S0+LuckyRoute` orthogonality check.<br>2. Download **`Jundot/GLM-5.3-Flash-oQ4e-mtp`** (`173.6 GiB`) → run `generalize_eval` + **2nd live `oMLX` physical SSD-offload + MTP** paired A/B (`Baseline` vs `LuckyRoute`). |
| **P2 (2nd Hardware — M5 Pro 64 GB)** | **User (SSH / `oMLX >= v0.8.8`)** + Swarm | Pull **`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`** (`54.5 GiB`, replacing local `botdevhq` Lossless) onto M5 Pro 64 GB (`oMLX v0.8.8/v0.8.9` native Nano MoE offload + NAX GDP); run real **physical SSD-offload** paired A/B (`resident=0.65–0.75`, default `48 GiB` & `56 GiB` `sysctl`). |
| **P3 (Paper & Video Release)** | Swarm + `crouter` batch + **User** | *(Optional: add `NemoChonk-Flash-422B-oQ4e-mtp` or `GLM-5.4` if `oMLX` ships `glm_loop`.)* Generate publication SVG/PDF figures, grade/polish LaTeX via `crouter openrouter z-ai/glm-5.3:free`, freeze **`LuckyRoute`** arXiv manuscript, and record User's M2 Ultra + M5 Pro demo video. |
