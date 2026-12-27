# LuckyRoute Release Notes, Technical Blog & Social Copy

All live throughput, SSD I/O, power, and accuracy numbers below were measured on a 192 GB Apple M2 Ultra Mac Studio (`Mac14,14`) against unmodified checkpoints with `omlx-steer` disabled. CPU hardware-calibrated trace simulations are labeled separately.

---

## 1. Technical Blog Post (English)

### LuckyRoute: Joint Capacity, Metal Batch-Union Routing, and Cross-Layer Prefetch for SSD-Offloaded MoE Inference

Running a 400B–600B Mixture-of-Experts (MoE) model locally on a 192 GB unified-memory Mac runs into an NVMe latency bottleneck as soon as multi-token speculative decoding (MTP) is turned on. Even when half of all experts sit in RAM, verifying an `nb = 5..8`-token draft batch fans out across the union of experts requested by every draft token. On a 384-expert layer, that verify fan-out pulls 1.5–1.9 GB from NVMe per cycle (`~190 ms` SSD read time vs. a `~60 ms` GPU compute window). On a 192 GB M2 Ultra running unmodified 475 GB `DeepSeek-V4.1-Flash-1214`, `oMLX` with lossless Metal kernels averages `20.73 tok/s` across a 20-task coding/math/JSON suite—reading `1,401.4 GB` from SSD while the GPU idles at `6.8 W`—and drops to `15.0 tok/s` pure decode at 18.4k coding-agent context.

Pure lossless caching cannot clear that gap on its own: even an offline Belady oracle still incurs `2.21%` cold misses at `r = 0.48` residency (`3.74%` at `r = 0.35`).

We are open-sourcing **LuckyRoute** (`Apache-2.0`), an inference plugin and fused Metal routing library for `oMLX` / MLX that leaves base checkpoint weights untouched (`0.0-ULP` exact when turned off), uses zero extra unified RAM (`sum = 7,680` resident slots = `128.87 GiB` conserved on DeepSeek-V4.1), and adds only a `28.53 MB` prefetch sidecar (`0.006%` of the 475 GB checkpoint)—plus a zero-calibration online mode that requires no offline traces at all.

#### Why Deep Layers Can Spare Slots: Depth-Sensitivity Decay Across 4 MoE Families

Full-vocabulary KL perturbation profiling across four distinct 2026 MoE architectures shows that routing sensitivity drops by 1.5–2.4 orders of magnitude with layer depth (the three non-DeepSeek checkpoints are evaluated on 1,024 disjoint external HumanEval+GSM8K tokens):
- `DeepSeek-V4.1-Flash-1214` (40L, 384E/top-6, `sqrtsoftplus`, MLA+CSA2): `238x` max/min KL decay (`L01: 0.0761` vs. `L39: 0.00032`), with local super-quadratic convexity $K(s) = 3.093\,s^{2.361}$ ($R^2 = 0.9989$ over $s \in [0.215, 0.354]$).
- `Qwen4-35B-A3B-oQ4e-mtp` (40L, 256E/top-8, `softmax`, Gated DeltaNet+QSA+PLE): `35.2x` external-1024 (`98.5x` on 256-token probe).
- `NemoChonk-Nano-95B-oQ4e-mtp` (28 MoE L, 512E/top-10, normalized `sigmoid`, Shortcut Latent MoE+Mamba2-GDP): `223.1x` at `r = 0.72` (64 GB M5 Pro residency parity; `31.4x` at `r = 0.48`).
- `GLM-5.3-Flash-oQ4e-mtp` (42 MoE L, 288E/top-8, grouped `sigmoid`, KDA+DSA+Hyper-Connections): `42.4x` max/min (`8.4x` shallow/deep) at `r = 0.48`.

#### Three Co-Designed Components

1. **Head 0 (Sensitivity-Aware Capacity Allocator)**: Frequency-only allocators park 232–240 slots per layer in `L37–L39` (`KL = 0.00032`) while starving `L00–L11`. Our Lagrangian solver reallocates 700–1,000 fixed slots from `L24–L39` (`175 -> 141` avg) into shallow/mid layers and attention-boundary layers (`L15/L19/L23`) at zero extra RAM. Pure held-out validation optimization (`KL = 0.2832`) matches live-calibrated allocation (`0.2827`) within `0.18%`.
2. **Head 1 (Redundancy-Aware & 2-Stage Speculative Batch-Union Metal Kernel)**: `hotroute_spec_batch_union` executes in `7.8–8.9 us/layer` inside a single Apple Silicon threadgroup (`5.96e-8` max FP32 weight deviation vs. reference). Stage 1 applies a depth-tapered cold penalty modulated by live spectral cosine similarity $\max_{r \in R_L}\langle u_e, u_r\rangle$, while protecting Rank-0 and anchor token 0 (`0.85`) and normalizing weights strictly from unperturbed router scores. Stage 2 implements **Batch-Union Free-Riding**: any cold expert committed by at least one token in the verify batch has its penalty zeroed for all other tokens in the same batch, restoring speculative acceptance at provably zero extra SSD reads (`has_cold` fast-exit skips Stage 2 on ~90% of layer calls).
3. **Head 2 (`DirectLogitRes` Multi-Horizon Prefetcher)**: A `28.53 MB` (`5120 -> 64 -> 384`, trained in `77s`) lookahead network at `m = 1, 2` conditioned on Head 1's effective bias. It reaches `74.60%` surviving-miss F1 at `m = 1` (`L14->L15 +21.1%`) and cuts cold misses by `21.2%–25.1%` even in `0.0-ULP` lossless mode.

#### Live M2 Ultra Measurements

- **20-Task Suite + 18.4k Context**: Mean throughput rises `20.73 -> 53.38 tok/s` (`2.58x`, peak `75.4`), pass@1 holds (`18/20 -> 19/20`), SSD reads drop `1,401.4 -> 101.8 GB` (`13.8x` reduction), and 18.4k pure backbone decode drops from `21.07s` to `8.22s` (`15.0 -> 38.0 tok/s`, `2.56x`, MTP `4.05 tok/cyc`).
- **Full 3-Head Co-Design (identical `128.87 GiB` RAM, 10-request multi-context suite)**: Reaches `55.9 tok/s` (`Base`) and `60.2 tok/s` (`Turbo`) at 18k context, `44.6–51.5 tok/s` at 52.4k context, and cuts 10-request SSD traffic another `75.8%–79.1%` (`431.7 -> 104.4 / 83.9 GB`) over 2-head routing+prefetch.
- **2x2 Kernel–Algorithm Orthogonality (`SpeedBench`, `n = 3`, 95% CIs)**: At 50k context, lossless Metal/I/O kernels alone give `1.03x` (`17.1 -> 17.6 tok/s`, GPU stuck at `13.8 W`); LuckyRoute on stock kernels cuts SSD reads `34.8x` (`66.1 -> 1.9 GiB`) to `28.5 tok/s`; combined they reach `47.5 tok/s` at 50k and `60.4 [50.4, 70.4] tok/s` coding warm (`¥6.40 / 1M` 24/7). `Head 0 Only` (`23.9 tok/s`, `94.80%` hit) confirms capacity reallocation requires Head 1 to absorb deep misses.
- **Live 5-Mode Full-Stack Serving (`r = 0.48`, `K = 176` sync hot-init)**: Over lossless kernels (`18.82 tok/s`, `332.5 GB` SSD), `Calibrated LuckyRoute` hits `38.75 tok/s` (`2.06x`, `-39.3%` SSD), 3-action `Elastic-K` (`Fetch / Substitute / Drop`) hits `36.30 tok/s` (`1.93x`, coding peak `44.70 tok/s`), `Zero-Shot Online` hits `33.15 tok/s` (`1.76x`, coding peak `44.00 tok/s`, lowest TTFT `15.65 s`) with zero offline calibration, and `Entropy-Gated + Clique` hits `31.93 tok/s` (`1.70x`).
- **4-Family Live A/B & Iso-RAM 2-Bit Trellis (`oQ2h`) Comparison**: At matched `~146–150 GiB` unified RAM, unmodified FP4/FP8 + LuckyRoute beats stock `oMLX 0.8.9` 2-bit Trellis (`oQ2h`) by `3.07x` cold (`45.5` vs. `14.8 tok/s`), `1.92x` warm (`56.9` vs. `29.6`, even with 2-bit 100% in RAM), and `2.07x` at 50k (`48.2` vs. `23.3`). Live speedups hold across `GLM-5.3-Flash` (`6.0 -> 15.9 tok/s`, `2.65x`), `NemoChonk-Nano-95B` (`21.5 -> 33.2` cold / `33.5 -> 41.1` warm), and `Qwen4-35B-A3B` (`46.8 -> 57.9 tok/s`, `1.24x`).
- **628-Task `QualityBench` & 2,048-Token `WikiText-2`**: Statistically indistinguishable from exact offload across all benchmarks (`p >= 0.45`), including an exact `85/100` level-by-level tie on stratified `MATH-500` (Level 5 `15/20`, `p = 1.000`) at `54.11 tok/s` (`2.40x`) and `94/100` on strict `MBPP+` at `47.67 tok/s` (`2.52x`), plus `76/80` exact ties on Nano-95B and Qwen4-35B. Continuous `WikiText-2` PPL drift is `+2.99%` (`3.0849` vs. FP4 `2.9953`), nearly half of 2-bit Trellis (`3.1578`, `+5.43%`), with `-19.5%` lower KL than Margin-Bounded CECAR at matched misses and `-43.5%` lower aggressive-tier KL under token-adaptive entropy gating.

#### CPU Trace Simulations, Economics & Open Boundaries

In deterministic hardware-calibrated CPU trace simulations, adaptive burst/tree speculation reaches a `2.95x` geometric-mean speedup across `20/20` family x regime cells (avoiding blind `d = 12` cold-union stalls that regress `18/20` cells), and a 3-tier `4-bit Hot RAM -> 2-bit Warm RAM -> 4-bit Cold SSD` allocator cuts DeepSeek-V4.1 trace SSD misses by `-64.8%` at `+0.23%` estimated $\Delta$PPL with automatic KKT back-off on saturated caches.

On economics: buying a ¥45,000 Mac Studio solely for low-duty-cycle token generation (`¥30.1–41.8 / 1M` output at 20% desk utilization) does not beat low-cost cloud APIs (`¥1.58–2.16 / 1M` on OpenRouter). On an already-owned workstation, marginal electricity is `¥0.09–0.14 / 1M` input, `~¥0.00 / 1M` prefix-cache read, and `¥0.50–0.68 / 1M` output—making local serving compelling for offline code privacy (`:tee` cost parity at 24/7 `¥6.44–8.89 / 1M`), long-context prefix-cache agent loops, and `4.8x–13.8x` lower soldered-SSD wear.

Current boundaries: all live GPU runs were collected on one 192 GB M2 Ultra host (our one-command 64 GB M5 Pro Mac mini kit is in `scripts/m5_pro_setup_and_bench.sh` awaiting physical second-host execution); 4 lossless I/O and MTP pull requests are currently open under review across `jundot/omlx` (`#6684`, `#6685`), `Neywa-Labs/mlx-vlm` (`#3059`), and `vllm-project/vllm-metal` (`#1721`), with additional `oMLX` Metal kernel patches awaiting manual PR-template sign-off; and cross-device runtime policy transfer (RSI) is specified as follow-up work in `docs/RSI_ARCHITECTURE_SPEC.md`.

Repository: `https://github.com/Luckycat133/LuckyRoute`

---

## 2. 中文技术长文（知乎 / 公众号版）

### 开源 LuckyRoute：不改底座权重、不加 1 MB 内存，在 192 GB Mac Studio 上把 475 GB DeepSeek-V4.1 推到 60 tok/s

在 192 GB 统一内存的 Mac Studio（M2 Ultra）上本地跑 475 GB 的 `DeepSeek-V4.1-Flash-1214`，真正的卡点不是 GPU 算力，而是多 token 投机解码（MTP）下的**固态硬盘读取放大**。即便一半专家常驻内存，当一轮投机校验同时塞进 5–8 个草稿 token 时，各 token 路由专家的并集仍会在每层扫出几十个冷专家，单轮校验读取 1.5–1.9 GB NVMe 数据（I/O 耗时约 190 ms，远超约 60 ms 的 GPU 计算窗口）。实测关闭路由协同的无损基线在 20 题代码/数学/JSON 套件上均速仅 `20.73 tok/s`，GPU 平均功耗趴在 `6.8 W`，20 道题累计读取 `1,401.4 GB` 固态硬盘；到了 18.4k 上下文代码审查场景，纯解码跌至 `15.0 tok/s`。离线 Belady 最优缓存下界证明，即便预知未来，在 `r = 0.48` 驻留率下仍有 `2.21%` 的硬缺失，单靠无损缓存无法填平延迟鸿沟。

今天我们按 Apache-2.0 协议开源 **LuckyRoute**：不修改原模型任何权重字节（关闭时 `0.0-ULP` 严格一致）、不增加统一内存预算（DeepSeek-V4.1 总常驻槽位严格守恒为 `7,680` 槽 = `128.87 GiB`），外挂预取权重仅 `28.53 MB`（原模型的 `0.006%`），并提供免离线标定的零校准在线模式。

#### 核心实测规律与三头设计

我们在四个架构迥异的 2026 开源 MoE 家族上测得同一条规律（非 DeepSeek 三族均在严格隔离的外部 1,024-token HumanEval+GSM8K 语料上验证）：路由扰动的全词表 KL 敏感度随层深呈 1.5–2.4 个数量级的指数衰减——`DeepSeek-V4.1` 衰减 `238x`（`L01: 0.0761` -> `L39: 0.00032`，局部凸幂律拟合 $K(s)=3.093\,s^{2.361}$，$R^2=0.9989$）、`Qwen4-35B-A3B` 外部测试集衰减 `35.2x`（探针 `98.5x`）、`NemoChonk-Nano-95B` 在 64 GB 内存驻留比（`r = 0.72`）下衰减 `223.1x`、`GLM-5.3-Flash` 衰减 `42.4x`。

1. **Head 0（敏感度感知容量分配）**：原版纯频次分配器在极不敏感的 `L37–L39` 每层占了 232–240 个槽位，却让浅层缺槽读盘。Head 0 在 `∑ C_L = 7,680` 严格守恒下把深层 700–1,000 个槽位挪给浅中层与注意力切换边界层（`L15/L19/L23`）。独立验证集求解与在线反馈校准的 KL 仅差 `0.18%`（`0.2832` vs `0.2827`）。
2. **Head 1（冗余调制与单线程组 Metal 批并集路由）**：单线程组内核 `hotroute_spec_batch_union` 每层耗时仅 `7.8–8.9 us`（FP32 权重最大偏差 `5.96e-8`）。第一阶段结合层深渐进惩罚、在线谱嵌入余弦相似度、Rank-0 主专家保护与锚点 Token-0 保护，且组合权重严格用未扰动原始分数归一化；第二阶段执行**同批次顺风车（Batch-Union Free-Ride）**——只要校验批次中任意 token 已决定从 SSD 读取冷专家 `e`，同批其余 token 对 `e` 的惩罚清零，零额外 SSD 读取即可提升投机接受率（90% 以上层通过 `has_cold` 直接快速退出）。
3. **Head 2（`DirectLogitRes` 跨层两步预取）**：体积 `28.53 MB`，本地 77 秒训练完成。它以 Head 1 生效偏置为条件预测存活冷缺失（`m = 1` F1 达 `74.60%`，`L14->L15` 提升 `+21.1%`），即便在纯 `0.0-ULP` 无损路由下也能在线削减 `21.2%–25.1%` 冷缺失。

#### 192 GB M2 Ultra 真机实测（零 `omlx-steer` 干预）

- **20 题可执行套件 + 18.4k 代码审查**：均速 `20.73 -> 53.38 tok/s`（`2.58x`，峰值 `75.4`），通过率 `18/20 -> 19/20`，总 SSD 读取 `1,401.4 -> 101.8 GB`（`-13.8x`）；18.4k 纯解码从 `21.07s` 缩至 `8.22s`（`15.0 -> 38.0 tok/s`，`2.56x`，MTP 恢复至 `4.05 tok/cyc`）。
- **三头协同对比双头基线（同为 `128.87 GiB` 内存，10 请求多上下文基准）**：18k 代码生成达 `55.9–60.2 tok/s`，52.4k 长上下文达 `44.6–51.5 tok/s`，10 请求累计 SSD 读取较双头方案再降 `75.8%–79.1%`（`431.7 -> 104.4 / 83.9 GB`）。
- **2x2 算子–算法正交实验（`SpeedBench`, `n = 3`）**：50k 上下文下，单开底层无损算子仅 `17.1 -> 17.6 tok/s`（`1.03x`）；原厂算子单开 LuckyRoute 将 SSD 读取砍掉 `34.8x`（`66.1 -> 1.9 GiB`），提速至 `28.5 tok/s`；两者叠加达 `47.5 tok/s`（热缓存写代码 `60.4 tok/s`，24/7 折旧成本 `¥6.40/1M`）。单开 `Head 0 Only`（`23.9 tok/s`）验证了抽走深层槽位必须有 Head 1 兜底。
- **5 模式全栈真机服务（`r = 0.48`, `K = 176`）**：对比纯无损算子基线（`18.82 tok/s`），校准版达 `38.75 tok/s`（`2.06x`），三动作 `Elastic-K` 达 `36.30 tok/s`（`1.93x`，写代码峰值 `44.70`），完全免离线标定的 `Zero-Shot Online` 达 `33.15 tok/s`（`1.76x`，写代码峰值 `44.00`，TTFT 最低 `15.65 s`），`Entropy-Gated + Clique` 达 `31.93 tok/s`（`1.70x`）。
- **同内存对决 2-bit Trellis（`oQ2h`）与四家族真机 A/B**：在约 `146–150 GiB` 同等统一内存下，不改权重的 FP4/FP8 + LuckyRoute 对比原版 `oMLX 0.8.9` 的 2-bit Trellis，冷启动快 `3.07x`（`45.5` vs `14.8`）、热缓存写代码快 `1.92x`（`56.9` vs `29.6`，哪怕 2-bit 已 100% 驻留内存）、50k 快 `2.07x`（`48.2` vs `23.3`）。同机实测 `GLM-5.3-Flash` 提速 `2.65x`（`6.0 -> 15.9`）、`NemoChonk-Nano-95B` 冷启 `1.54x` / 热 `1.23x`、`Qwen4-35B-A3B` 提速 `1.24x`（`46.8 -> 57.9`）。
- **628 题 `QualityBench` 与 2,048-token `WikiText-2`**：三模型族全部配对检验与无损基线无统计显著差异（`p >= 0.45`），其中分层 `MATH-500` 100 题 `85/100` 逐级精确打平（L5 `15/20`, `p = 1.000`, `54.11 tok/s` = `2.40x`），严格版 `MBPP+` `94/100`（`47.67 tok/s` = `2.52x`）。连续 `WikiText-2` PPL 漂移仅 `+2.99%`（低于 2-bit 的 `+5.43%`），同等缺失率下全词表 KL 较 CECAR 低 `19.5%`，激进档叠加词元自适应熵门控后 KL 降低 `43.5%`。

#### 轨迹模拟边界、成本实话与开源进展

在明确区分于真机实测的 CPU 硬件校准轨迹模拟中，我们还验证了自适应突发/树状投机（5 家族 x 4 工况 20 格全部非退化，几何平均提速 `2.95x`）以及带 KKT 损益平衡自动退避的 `4-bit 热内存 / 2-bit 暖内存 / 4-bit 冷 SSD` 三层混合精度架构（DeepSeek-V4.1 验证轨迹减少 `64.8%` SSD 缺失，预估 $\Delta$PPL 仅 `+0.23%`）。跨设备运行时策略迁移（RSI）已作为独立后续方向整理在 `docs/RSI_ARCHITECTURE_SPEC.md`。

经济账同样坦诚：按桌面 20% 利用率摊销 4.5 万元机器折旧，每百万输出 token 成本约 `¥30.1–41.8`，为省 API 钱专门买机器并不划算（OpenRouter 低价节点仅 `¥1.58–2.16`）；但对已购工作站的开发者，边际电费仅 `¥0.09–0.14` 输入、`≈ ¥0.00` 前缀缓存读、`¥0.50–0.68` 输出，在隐私代码不出本机、50k+ 高频前缀缓存循环以及降低 `4.8x–13.8x` 板载 SSD 磨损上非常实用。

局限说明：当前真机数据均采集自单台 192 GB M2 Ultra，64 GB M5 Pro Mac mini 一键复现包（`scripts/m5_pro_setup_and_bench.sh`）已就绪待第二硬件实测；4 个纯无损底层 I/O 与投机 PR 目前在 `jundot/omlx`（`#6684`, `#6685`）、`Neywa-Labs/mlx-vlm`（`#3059`）和 `vllm-project/vllm-metal`（`#1721`）开放待审（尚未合入）。

仓库地址：`https://github.com/Luckycat133/LuckyRoute`

---

## 3. X / Twitter 6-Post Launch Thread (Plain Text Copy, Zero Markdown Inside Posts)

Post 1/6
[Attach: docs/figures/fig5_joint_breakthrough_io.svg]
Running 475 GB DeepSeek-V4.1 on a 192 GB M2 Ultra hits an NVMe latency bottleneck under multi-token speculative decoding (nb = 5..8): draft verify fan-out pulls 1.5-1.9 GB from SSD per cycle (~190 ms I/O vs ~60 ms GPU compute), leaving the GPU at 6.8 W and 15-20 tok/s.

We open-sourced LuckyRoute (Apache-2.0): zero base-weight edits, zero extra RAM, 28.53 MB sidecar (plus a 0-calibration online mode), lifting 18k coding agents to 55.9-60.2 tok/s.

Post 2/6
[Attach: docs/figures/fig4_cross_arch_universality.svg]
Why can we avoid uniform routing quality loss? Full-vocab KL perturbation sensitivity drops by 1.5-2.4 orders of magnitude from shallow to deep layers across 4 distinct MoE families:
- DeepSeek-V4.1 (384E, sqrtsoftplus): 238x (L01 0.0761 -> L39 0.00032)
- Qwen4-35B (256E, softmax, ext-1024): 35.2x (98.5x probe)
- NemoChonk-Nano-95B (512E, sigmoid, r=0.72): 223.1x
- GLM-5.3-Flash (288E, grouped sigmoid): 42.4x

Post 3/6
[Attach: docs/figures/fig1_depth_sensitivity_head2.svg]
Frequency-only caches park 232-240 RAM slots/layer on L37-L39 (KL = 0.00032) while starving shallow layers. LuckyRoute couples 3 heads under fixed 7,680 slots (128.87 GiB):
- Head 0: Lagrangian slot shift from deep to shallow/boundary layers (held-out val matches live-calib within 0.18%)
- Head 1: <9 us/layer single-threadgroup Metal batch-union free-ride + Rank-0 protection
- Head 2: 28.53 MB DirectLogitRes lookahead (74.6% surviving-miss F1; -21% to -25% misses even at 0.0-ULP lossless)

Post 4/6
[Attach: docs/figures/fig7_orthogonality_2x2.svg]
Live 192 GB M2 Ultra measurements (unmodified checkpoints, zero steering):
- 20-task suite: 20.73 -> 53.38 tok/s (2.58x), SSD reads 1,401.4 -> 101.8 GB (-13.8x), 18.4k pure decode 15.0 -> 38.0 tok/s (2.56x)
- 2x2 orthogonality at 50k ctx: lossless kernels alone 17.1 -> 17.6 tok/s (1.03x); LuckyRoute on stock kernels cuts SSD 34.8x (66.1 -> 1.9 GiB) to 28.5 tok/s; combined 47.5 tok/s (60.4 tok/s coding warm)
- Live 5-mode serving (r=0.48): 18.82 -> 38.75 Calibrated (2.06x), 36.30 Elastic-K (1.93x), 33.15 Zero-Shot Online (1.76x, 0 offline calibration)

Post 5/6
[Attach: docs/figures/fig8_multimodel_live_ab.svg]
Accuracy & iso-RAM 2-bit comparison:
- 628 paired tasks across 3 families match exact offload (p >= 0.45): stratified MATH-500 exact 85/100 level-by-level tie (L5 15/20, p = 1.000) at 54.11 tok/s (2.40x); MBPP+ 94/100 at 47.67 tok/s (2.52x)
- At ~146-150 GiB RAM, unmodified FP4/FP8 + LuckyRoute runs 1.92x-3.07x faster than stock oMLX 0.8.9 2-bit Trellis (oQ2h) even when 2-bit is 100% in RAM, with nearly half the WikiText-2 PPL drift (+2.99% vs +5.43%)
- Live gains on GLM-5.3-Flash (2.65x), Nano-95B (1.54x cold), Qwen4-35B (1.24x)

Post 6/6
Honest cost math & current limits:
Do not buy a ¥45k Mac Studio just to save API fees (at 20% desk duty cycle, ¥30-42/1M out loses to OpenRouter's ¥1.58-2.16/1M). On hardware you already own, marginal power is ¥0.50-0.68/1M out and ~¥0.00/1M prefix-cache read, with 4.8x-13.8x less SSD wear.

Live GPU runs are M2 Ultra so far (M5 Pro 64 GB script ready in repo; multi-family burst/tree & 3-tier 4b/2b/SSD extensions are CPU trace sims; 4 lossless I/O & MTP PRs open upstream).
Code & paper: https://github.com/Luckycat133/LuckyRoute
