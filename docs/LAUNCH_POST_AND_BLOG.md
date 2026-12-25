# LuckyRoute Open-Source Launch Post, Technical Blog & Launch Thread

> All figures strictly grounded in verified M2 Ultra (`192 GB`) measurements (`README.md`, `docs/EXPERIMENT_MASTER_PLAN.md`, `artifacts/deepseek_v41_v3_ablation.json`, `artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp_ext1024.json`). Ongoing P1/P2 open benchmarks are explicitly labeled as in-progress.

---

## 1. GitHub / Technical Blog Post (English, ~650 words)

### **LuckyRoute: Breaking the NVMe Bandwidth Wall for SSD-Offloaded MoE LLMs via Joint Capacity–Routing–Prefetch Co-Design**

Running frontier 400B–600B Mixture-of-Experts (MoE) models locally on a 192 GB unified-memory workstation hits an unforgiving physics wall: even with half of all experts resident in RAM, **speculative decoding multiplies cold-expert misses**. When an `nb = 5` to `8`-token draft verification batch enters a 384-expert layer, the union of routed experts across the draft tokens explodes ("verify fan-out"), turning a fast GPU into an NVMe wait loop. On a 192 GB Apple M2 Ultra running pristine 475 GB `DeepSeek-V4.1-Flash-1214`, stock `oMLX` R10 spends most of its time stalled on SSD reads — averaging **`20.73 tok/s`** across a 20-task executable coding/math/JSON suite (`1,401.4 GB` total SSD reads, `6.8 W` average GPU power) and **`15.0 tok/s`** pure decode at 18.4k coding-agent context.

Today we are open-sourcing **LuckyRoute** (`moe-hotroute`), a zero-base-weight-mutation **3-Head Co-Design** (`28.5 MB` sidecar = **0.006%** of a 475 GB model, **zero additional unified RAM**) built around one empirical discovery: across completely distinct frontier MoE architectures, routing perturbation sensitivity decays exponentially with layer depth by **1.5–2.4 orders of magnitude** (`238×` max/min on DeepSeek-V4.1, `98.5×` internal / `35.2×` external-1024 on Qwen4-35B-A3B, `108.9×` on Mistral-5-Nano-95B at 64 GB M5 Pro residency).

#### The 3-Head Co-Design (`∑ C_L = 7,680` Slots Strictly Conserved)
1. **Head 0 — Sensitivity-Aware Capacity Allocator**: Trace-only allocators (`MoE-CORE v2`) park `232–240` resident slots per layer on ultra-insensitive deep layers (`L37–L39`, `KL ≈ 0.00032`) while starving shallow layers (`L00–L11`, up to `238×` more sensitive). Our Lagrangian joint solver shifts fixed slots from deep layers (`175 → 141` avg in `E10`) into shallow/mid layers (`210 → 231` / `190 → 216` avg) and attention-boundary spikes (`L15/L19/L23`) at **zero extra RAM**. Empirical KL-convexity fitting on measured Pareto points yields $K(s) = 3.093 \cdot s^{2.3608}$ ($R^2 = 0.9989$), and our anti-circularity ablation confirms that a pure validation-only allocation (`est_KL = 0.2832`) matches live-feedback calibration (`0.2827`) within **`0.18%`** (`≤ 1` slot/band).
2. **Head 1 — Depth-Tapered Redundancy & Fused Metal Speculative Batch-Union Router**: A single-threadgroup Metal kernel (`hotroute_spec_batch_union`, `5.96e-8` exact parity, `has_cold` fast-exit) combines depth-tapered cold penalties with live functional redundancy $\max_{r \in R_L} \langle u_c, u_r \rangle$, protects each token's dominant rank-0 expert and anchor token 0 (`spec_anchor_scale = 0.85`), and applies **Batch-Union Free-Ride**: once any token in an `nb`-token verify batch commits to fetching cold expert `e`, `e` becomes zero-cost for every other token in the batch.
3. **Head 2 v2 — Co-Designed `DirectLogitRes` Multi-Horizon Prefetcher**: A `28.5 MB` (`5120 → 64 → 384`, trained in `77s`) lookahead head conditioned on Head 1's effective routing bias boosts `m = 1` surviving-miss F1 from `71.31% → 74.60%` (`L14→L15 +21.1%`) and cuts **pure `0.0 ULP` lossless** cold misses by **`-21.2%` to `-25.1%`** on live `omlx serve`.

#### Verified M2 Ultra Results (Pristine Zero-Steering Weights)
- **20-Task Executable Suite + 18.4k Context (`E8` vs Stock `off`)**: Throughput jumps `20.73 → 53.38 tok/s` (`2.58×`, peak `75.4`), 20-task pass@1 holds (`18/20 → 19/20`), total SSD reads plunge **`1,401.4 GB → 101.8 GB (-13.8×)`**, and 18.4k pure decode jumps **`15.0 → 38.0 tok/s (2.56×)`** while restoring DSpark MTP acceptance to `4.05 tok/cyc` (`77.5%`).
- **3-Head Joint Breakthrough (`E10/E11` vs `E8` on identical `128.87 GiB` RAM, 10-request multi-context benchmark)**:
  - **`E10_joint_fast_v2` (Production Default)**: **`55.9 tok/s`** at 18k ctx (`99.3%` hit, `8.4 GB` SSD), **`43.4–44.6 tok/s`** at 52.4k ctx, cutting 10-request SSD reads **`431.7 → 104.4 GB (-75.8% vs E8)`** with `4/5` guards passing.
  - **`E11_joint_turbo_v2` (Extreme Speed)**: **`60.2 tok/s`** at 18k ctx (`6.04 tok/cyc`, `99.5%` hit, `5.9 GB` SSD), **`47.3–51.5 tok/s`** at 52.4k ctx, cutting 10-request SSD reads to **`83.9–90.4 GB (-79.1% vs E8)`**.
- **Pristine Official `QualityBench` (268 Paired Tasks, Zero Steering)**: **`E13_lucky_pareto`** matches lossless **`E0_stock`** with **exact paired McNemar `p = 1.000`** (`258/268 = 96.27%` vs `259/268 = 96.64%`): **HumanEval-164** `95.73%` vs `96.95%` (`p = 0.727`) at **`56.18` vs `20.63 tok/s` (`2.72×`)**, **GSM8K-100** **`97.00%` vs `96.00%`** (`p = 1.000`, `0` truncations) at **`53.84` vs `22.20 tok/s` (`2.43×`)**, and **NIAH (5k–41k)** **`4/4` vs `4/4`** at **`46.28` vs `12.45 tok/s` (`3.72×`)**.
- **2×2 Kernel–Algorithm Orthogonality (`SpeedBench`, `n=3`, 95% CIs)**: Custom R8–R10 Metal kernels *alone* give only `1.03×` (`17.1 → 17.6 tok/s` at 50k ctx) because NVMe reads starve the GPU at `13.8–15.3 W`; LuckyRoute on *stock* kernels alone cuts 50k SSD reads **`34.8×` (`66.1 → 1.9 GiB`)** for `1.50×–2.13×` speedup; together they unlock super-linear roof-line synergy (`60.4 [50.4, 70.4] tok/s` coding warm on `E13`, `¥6.40/1M` 24/7; `47.5 tok/s` at 50k on `E10`, `GPU 15 → 50.6 W`).
- **4-Architecture Generalization (External 1,024-tok HumanEval+GSM8K)**: Verified across **DeepSeek-V4.1 (`238×`)**, **Qwen4-35B-oQ4e-mtp (`35.22×`, `-79.7%` misses, 5/6 DLR pairs `+4.6% to +16.3%`)**, **NemoChonk-Nano-95B-oQ4e-mtp (`223.1×` at `r=0.72`, `-61.4%` misses, `PPL -0.04%`, `Top-5=100%`)**, and **GLM-5.3-Flash-oQ4e-mtp (`42.36×`, `-75.9%` misses, `Top-5=99.9%`, `L40→41 +8.6%` DLR)**.
- **Honest Economics**: On an already-owned M2 Ultra, LuckyRoute's marginal electricity cost is **`¥0.09–0.14 / 1M` input**, **`≈ ¥0.00 / 1M` prefix-cache read**, and **`¥0.50–0.68 / 1M` output** (vs. OpenRouter's cheapest `¥0.13–0.27` input and `¥1.58–2.16` output; 24/7 amortized local total `¥7.15–7.42 / 1M` output, or `¥30–42 / 1M` at 20% desk utilization). Local does not beat bulk cloud on hardware amortization — it wins on **privacy, zero-cost iterative prefix-cache loops, and `4.8×–13.8×` lower SSD wear**.

*(Figures: `docs/figures/fig1_depth_sensitivity_head2.svg` through `fig6_kl_convexity_and_head2_qwen4.svg`. Formal full-suite `QualityBench`, `S0` 2×2 orthogonality matrix, `1-bit UD-IQ1_M`, `GLM-5.3-Flash`, and physical M5 Pro 64 GB runs are underway.)*

---

## 2. 知乎 / 技术公众号精简长文版 (中文, ~650 字)

### **LuckyRoute：不加 1 MB 内存，用三头协同设计把 475 GB DeepSeek-V4.1 在 Mac Studio 上推到 60 tok/s**

在 192 GB 统一内存的 Mac Studio (M2 Ultra) 上本地部署 475 GB 的 `DeepSeek-V4.1-Flash-1214`，真正的瓶颈从来不是 GPU 算力，而是 **NVMe SSD 带宽墙与投机解码的“验证扇出”（Verify Fan-Out）**：当 DSpark MTP 一次验证 5–8 个草稿 token 时，每个 token 在 40 层 384 专家中各自路由，并集直接把冷专家未命中成倍放大。实测原版 `oMLX` R10 在 20 题代码/数学/JSON 基准上平均只有 **`20.73 tok/s`**，GPU 平均功耗才 **`6.8 W`**（90% 时间都在干等 SSD），20 题狂读 **`1,401.4 GB`** SSD；到了 18.4k 长上下文代码代理场景，纯解码更是跌到 **`15.0 tok/s`**。

今天我们开源 **LuckyRoute** (`moe-hotroute`)——一套**不改动任何基座权重、不增加 1 MB 统一内存、外挂权重仅 `28.5 MB`（原模型的 0.006%）** 的三头协同推理框架，其核心来自一条跨架构实测定律：**MoE 路由扰动的全词表 KL 敏感度随层深呈 1.5–2.4 个数量级的指数衰减**（DeepSeek-V4.1 `238×`、Qwen4-35B `35.2×–98.5×`、Mistral-5-Nano-95B `108.9×`）。

1. **Head 0（敏感度感知容量分配器）**：原版频次分配器（`MoE-CORE v2`）把 232–240 个常驻槽位浪费在极不敏感的深层（`L37–L39`, `KL=0.00032`），却让敏感度高出两个数量级的浅层挨饿。Head 0 在严格守恒总槽位 `∑C_L = 7,680`（零额外内存）的前提下，将深层槽位整体搬迁至浅中层和注意力边界层（`L15/L19/L23`）。实测 KL 凸指数拟合 $R^2=0.9989$（$\hat{\gamma}=2.361$），纯验证集求解与在线反馈校准仅差 **`0.18%`**，不存在循环论证。
2. **Head 1（深度衰减冗余路由 + 融合 Metal 投机批并集内核）**：在单线程组 Metal 内核（`hotroute_spec_batch_union`，数值精度 `5.96e-8`）内结合在线功能冗余、主专家 Rank-0 与锚点 Token-0 保护，并引入 **Batch-Union 顺风车**：验证批次中只要任意 token 决定从 SSD 加载冷专家 `e`，同批其余 token 即可零代价复用 `e`。
3. **Head 2 v2（`DirectLogitRes` 跨层多步预取头）**：仅 `28.5 MB`（77 秒本地训练完成），感知 Head 1 偏置后将存活冷未命中预测 F1 提至 **`74.60%`**；即便在 **0.0 ULP 绝对无损模式** 下也能在线砍掉 **`21.2%–25.1%`** 冷未命中。

**M2 Ultra 零审查干预（Pristine）实测成绩**：
- **20 题标准测试 + 18.4k 代理（`E8` vs 原版）**：均速 **`20.73 → 53.38 tok/s`（2.58×，峰值 75.4）**，通过率 `18/20 → 19/20`，总 SSD 读取从 **`1,401.4 GB` 暴降至 `101.8 GB`（-13.8×）**，18.4k 纯解码 **`15.0 → 38.0 tok/s`（2.56×）**。
- **三头完全体（`E10/E11` vs `E8`，同等 `128.87 GiB` 内存，10 请求多上下文基准）**：生产默认 **`E10`** 在 18k 场景达到 **`55.9 tok/s`**（99.3% 命中，SSD 读 `8.4 GB`）、52.4k 场景 **`43.4–44.6 tok/s`**，10 请求总 SSD 读取再降 **`-75.8%`**（`431.7 → 104.4 GB`）；极速档 **`E11`** 冲到 **`60.2 tok/s`**（18k）与 **`51.5 tok/s`**（52.4k），SSD 再降 **`-79.1%`**。
- **三架构泛化**：外部 1,024-token（`HumanEval+GSM8K`）测试中，`Qwen4-35B-A3B` 复现 `-79.7%` 冷未命中且 **5/6 层对 `DirectLogitRes` 正增益**（浅层最高 `+16.3%`，深层 `L38→39` 自然归零）；`Mistral-5-Nano-95B` 在 64 GB M5 Pro 内存比例下实现 **`98.60%`** 命中率且 `KL=0.0037`、`Top-5=100%`。

**坦诚算一笔账**：若把 4.5 万元 M2 Ultra 按桌面 20% 利用率摊销，本地每百万输出 token 综合成本约 `¥30–42`（24/7 满载摊销约 `¥7.2–7.4`），拼硬件折旧打不过 OpenRouter 云端最低价（`¥1.58–2.16`）；但对已购置机器的开发者，**边际电费仅 `¥0.09–0.14` 输入 / `≈ ¥0.00` 缓存读 / `¥0.50–0.68` 输出**，在高频长上下文前缀缓存循环、数据隐私与 **4.8×–13.8× SSD 延寿** 场景下优势显著。

*(配图见 `docs/figures/fig1`–`fig6`；完整 HumanEval 164 / GSM8K / NIAH 质量基准、1-bit GGUF 对比、GLM-5.3-Flash 与 M5 Pro 64 GB 实机评测正在推进中。)*

---

## 3. X / Twitter 6-Tweet Launch Thread (English)

**Tweet 1/6**
Running 475 GB DeepSeek-V4.1 on a 192 GB M2 Ultra hits a brutal NVMe wall: speculative decoding (`nb = 5–8`) multiplies cold-expert misses, leaving the GPU idling at 6.8 W and 15–20 tok/s.

We're open-sourcing **LuckyRoute** (`moe-hotroute`): a 28.5 MB (0.006%) 3-Head Co-Design adding **zero extra RAM** that pushes 18k coding agents to **55.9–60.2 tok/s**. 🧵👇
*(Attach `docs/figures/fig5_joint_breakthrough_io.svg`)*

**Tweet 2/6**
The core insight: MoE routing KL sensitivity decays **1.5–2.4 orders of magnitude** with layer depth across 3 completely different 2026 architectures:
• DeepSeek-V4.1 (`sqrtsoftplus`, 384E): **238×** max/min
• Qwen4-35B (`softmax`, DeltaNet, ext-1024): **35.2×** (`98.5×` internal)
• Mistral-5-Nano-95B (`sigmoid`, Mamba2-GDP, 64 GB M5 Pro parity): **108.9×**
*(Attach `docs/figures/fig4_cross_arch_universality.svg`)*

**Tweet 3/6**
So why park 232–240 RAM slots/layer on ultra-insensitive deep layers (`L37–L39`, `KL=0.00032`)?
LuckyRoute co-designs 3 heads at fixed `∑ C_L = 7,680` slots:
• **Head 0**: Sensitivity-aware Lagrangian RAM reallocation (KL convexity $R^2 = 0.9989$, anti-circularity diff **0.18%**)
• **Head 1**: Single-threadgroup Metal `Batch-Union` + Rank-0 protection (`5.96e-8` parity)
• **Head 2 v2**: 28.5 MB `DirectLogitRes` prefetcher (`74.6%` surviving-miss F1; **-21% to -25%** cold misses even at **0.0 ULP lossless**)
*(Attach `docs/figures/fig1_depth_sensitivity_head2.svg` + `fig6_kl_convexity_and_head2_qwen4.svg`)*

**Tweet 4/6**
Verified pristine zero-steering M2 Ultra results:
• **20-task suite (`E8` vs Stock R10)**: `20.73 → 53.38 tok/s` (**2.58×**, peak `75.4`), pass@1 `18/20 → 19/20`, SSD reads **`1,401.4 → 101.8 GB (-13.8×)`**, 18.4k pure decode `15.0 → 38.0 tok/s` (**2.56×**)
• **3-Head Joint (`E10/E11` vs `E8`, 10-req multi-ctx)**: **`55.9–60.2 tok/s`** @ 18k ctx, **`44.6–51.5 tok/s`** @ 52.4k ctx, SSD reads **`431.7 → 104.4 / 83.9 GB` (-75.8% / -79.1% vs E8)**
*(Attach `docs/figures/fig3_standard_20task_15k.svg`)*

**Tweet 5/6**
Honest local-vs-cloud math (no hype):
If you amortize a ¥45k Mac Studio at 20% desk utilization (`¥30–42 / 1M` out), cloud APIs (OpenRouter cheapest `¥1.58–2.16 / 1M` out) are cheaper.
On hardware you *already own*, marginal local cost is **`¥0.09–0.14` in / `≈¥0.00` cache / `¥0.50–0.68` out**, winning on privacy, free prefix-cache loops, and **4.8×–13.8×** less SSD wear.

**Tweet 6/6**
New verified overnight milestones:
• **268-task QualityBench**: `E13_lucky_pareto` = `258/268 (96.27%)` vs lossless `E0` `259/268 (96.64%)`, **paired McNemar `p = 1.000`** (`HumanEval-164` 95.7% @ **56.2 tok/s = 2.72×**; `GSM8K-100` **97.0%** @ **53.8 tok/s = 2.43×**; `NIAH` 4/4 @ **46.3 tok/s = 3.72×**)
• **2×2 Orthogonality**: Kernels alone `1.03×` → LuckyRoute alone `1.66×` (`-34.8×` SSD) → Together **`2.77×`**!
• **4 Frontier Families**: DeepSeek-V4.1 (`238×`), Qwen4-35B (`35.2×`), NemoChonk-Nano-95B (`223.1×`), GLM-5.3-Flash (`42.4×`).

Code, 7 SVG figures & paper in `moe-hotroute`. Next: upstream `llama.cpp` `deepseek41` 1-bit run & physical M5 Pro 64 GB. #MoE #AppleSilicon #MLX #LuckyRoute
