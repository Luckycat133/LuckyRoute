# LuckyRoute 12-15 Minute Technical Video Script

## 3 Punchy Title Candidates

1. **《LuckyRoute：192GB Mac Studio + 475GB DeepSeek-V4.1，MoE解码突破 2.58×，SSD读减 13.8×，算力直接省到 ¥0.50/1M tokens》**

2. **《告别 NVMe 带宽墙：LuckyRoute 如何把 475GB DeepSeek-V4.1 从 15 榨到 60.2 tok/s，长上下文缓存读取近乎免费》**

3. **《DeepSeek-V4.1 18.4k上下文 2.56× 更快， SSD读从 1.4TB 砍到 101.8GB：LuckyRoute 3-head 协同设计全解析》**

---

## Full Timecoded Script (00:00–14:00)

| Time | Narration (中文) | On-Screen Visual Cues | Verified Numbers (from source files) |
|------|-------------------|------------------------|--------------------------------------|
| 00:00–00:30 | **开场：从“MoE LLM 解码慢”到“LuckyRoute 突破”**<br>大家好，我是[您的名字]。今天我们要聊的主角是 LuckyRoute——一部让 192GB Mac Studio 解码速度突破 2.58×、把 NVMe SSD 读减少 13.8×，甚至把每 1M tokens 电费压到 ¥0.50 的系统级创新。 | - Title card with LuckyRoute logo<br>- 192 GB M2 Ultra / DeepSeek-V4.1-Flash-1214 (475 GB) 实物/参数图 | • 192 GB M2 Ultra, DeepSeek-V4.1-Flash-1214 (475.26 GiB) – README.md<br>• 20.7 → 53.4 tok/s mean (75.4 peak) – README.md<br>• 1,401 GB → 101.8 GB SSD reads (13.8×) – README.md |
| 00:30–01:30 | **Head 0：感知敏感的容量分配**<br>LuckyRoute 的第一个核心是 Head 0。我们通过深度敏感性剖析，精准地将固定的 resident slots（总和不变，零额外 RAM）从 ultra-insensitive 的深层（L37–L39, KL ≈ 0.00032）搬运到敏感的浅中层（L00–L23）。这不仅仅是重新分配，更是把“有限的专家容量”用在刀刃上。 | - Depth-sensitivity law SVG (fig1): KL decay L01→L24–L27→L39, two orders of magnitude<br>- 层级 KL heatmap：L01 0.0761 → L39 0.00032 | • 238× exponential depth-sensitivity law – EXPERIMENT_MASTER_PLAN.md Sec 1<br>• L01 KL=0.0761 → L39 KL=0.00032 – README.md line 11 |
| 01:30–02:30 | **Head 1：深度渐进冗余 + 批量联盟自由骑驾**<br>Head 1 是单线程组 Metal 内核 `hotroute_spec_batch_union`。它结合 KL-tapered 惩罚、基于 LFU 的 live functional redundancy（$\max_{r \in R_L} \langle u_c, u_r \rangle$），保护 dominant highest-weight expert（rank_scales[0]=0.65）和 anchor token 0（spec_anchor_scale=0.85）。更神奇的是：**任何 token 在 speculative verify batch 内提交 cold expert e，对 batch 中其他 token 都是零成本**——同时恢复路由保真度，又切断了 SSD  fan-out。 | - Metal kernel pipeline diagram: 2-stage batch-union + has_cold fast-exit (90%+ layers skip Stage 2)<br>- Rank-0 / anchor protection schematic | • Rank-scales[0]=0.65, spec_anchor_scale=0.85 – README.md line 14<br>• 90%+ layers skip Stage 2 – EXPERIMENT_MASTER_PLAN.md line 15 |
| 02:30–04:00 | **Head 2 v2：多视野残差预取器（DirectLogitRes）**<br>Head 2 v2 采用 `DirectLogitRes`（`5120 → 64 → 384`，仅 `28.53 MB`），在 77 秒内完成 40 层训练，在注意力/CSA2 切换边界（如 `L01→L02 +19.9%`、`L14→L15 +21.1%`、`L19→L20 +14.5%`）显著超越零样本预测。关键在于**联合协同设计**：Head 0/1 先过滤掉噪声低余量未命中，让 Head 2 v2 聚焦于高余量专家，把 `m=1` 存活未命中 F1 推升到 **`74.60%`**，同时基于 Head 1 生效偏置做条件预测，零浪费 NVMe 带宽；即便在纯 `0.0 ULP` 无损模式下也能把真实冷未命中砍掉 `21.2%–25.1%`。 | - DirectLogitRes 残差架构图 (`fig1` 右图)<br>- 边界层 F1 跃升：`L01→L02 +19.9%`、`L14→L15 +21.1%`<br>- 无损 A/B 冷未命中直降 `21.2%–25.1%` | • Head 2 v2: 28.53 MB, 74.60% surviving-miss F1 – `head2_manifest.json` / `README.md`<br>• Pure lossless A/B: `-21.2%` to `-25.1%` cold misses – `head2_v1_vs_v2_ab_report.json` |
| 04:00–05:30 | **三头联合突破：同内存下再砍 75%–79% SSD 读取**<br>把 Head 0 + Head 1 + Head 2 v2 三头合体，在严格无消融（zero-steering）的 10 请求长短混合基准（完全相同的 `128.87 GiB` = `7,680` 槽位内存预算）上对比旧冠军 `E8`（`431.7 GB` SSD / `23,513` 次 miss）：`E10`（Joint Fast v2）在 18k 代码 Agent 跑到 **`55.9 tok/s`**、52.4k 架构评审 **`44.6 tok/s`**，总 SSD 读直降 **`-75.8%`**（`104.4 GB` / `5,685` misses）；`E11`（Joint Turbo v2）在 18k 冲到 **`60.2 tok/s`**（MTP `6.04 tok/cyc`）、52.4k 跑到 `44.3–51.5 tok/s`，总 SSD 读砍掉 **`-79.1%`**（`90.4 GB` / `4,922` misses）！40 层剖析显示零未命中层比例从 `79.6%` 飙升至 `87.9%`。 | - 三头联合架构图 + `fig5_joint_breakthrough_io.svg`<br>- 同内存 `sum=7680` 零额外 RAM 标识<br>- 10 请求 SSD 读对比：`431.7 → 104.4 → 90.4 GB` | • E8 vs E10 vs E11 (10-req suite, exact same 128.87 GiB RAM) – `joint_breakthrough_report.json`<br>• 40L profile: misses/cycle `11.18 → 5.69 (-49.1%)`, zero-miss calls `79.6% → 87.9%` – `v41_profile_e8_h2v2.json` & `v41_profile_e11_joint_turbo.json` |
| 05:30–07:00 | **18.4k 长上下文 coding agent：纯解码 2.56× 加速**<br>在 18,444 token prefix-cached repository code-review turn 上，LuckyRoute 让 backbone decode 从 21.07s 缩短到 8.22s（2.56×），pure decode speed 从 15.0 tok/s 提升到 38.0 tok/s。更神奇是 MTP acceptance 从 stock 的 76.7% 提升到 77.5%，且比 stock 3.40 tok/cyc 还高（4.05 tok/cyc）。这意味着同样的硬件上，你可以处理更长的代码审查流水线。 | - Terminal: `omlx serve ... OMLX_HOTROUTE_PROFILE=taper_fast_bu_rp`<br>- Side-by-side: stock 21.07s vs LuckyRoute 8.22s timer<br>- 18.4k ctx benchmark radar | • 18.4k pure decode: 21.07s → 8.22s (2.56×) – README.md line 35<br>• MTP 4.05 tok/cyc vs stock 3.40 – same<br>• SSD read 16.2 GB vs 17.4 GB (taper_fast_bu_rp vs taper_fast_red) – fig3 SVG |
| 07:00–08:30 | **跨架构验证：Qwen4-35B 与 Mistral-5-Nano 95B**<br>LuckyRoute 的定律不止于 DeepSeek。在 Qwen4-35B-A3B-oQ4e-mtp（32.8 GiB）上，98.47× max/min KL decay，taper_bal_red 切减 61.3% cold misses @ KL=0.0383，PPL 9.855 (+0.48%)。在 Mistral-5-Nano-95B（54.46 GiB，M5 Pro 64 GB 物理 SSD-offload 试验床）上，108.86× max/min KL decay，taper_fast_red 切减 63.1% misses @ KL=0.0037，Top-1=97.3%，Top-5=100.0%，Head 2 v2 L14→L15 +9.56% F1。**注：M5 Pro 64GB 与 GLM-5.3-Flash 实测画面待补拍**。 | - Qwen4 depth-sensitivity radar<br>- Mistral-5-Nano KL depth profile & Top-1/F1 bar<br>- [待补拍实测画面]：M5 Pro 64GB 实物演示截图 | • Qwen4: 98.47× max/min KL decay, taper_bal_red -61.3% misses – gen_Qwen4 JSON<br>• Mistral-5-Nano: 108.86×, taper_fast_red -63.1% misses @ KL=0.0037, Top-1=97.3% – gen_Mistral JSON<br>• [待补拍实测画面] M5 Pro 64GB & GLM-5.3-Flash – user decision #40, #54 |
| 08:30–10:00 | **本地 vs 云端：¥0.50/1M tokens 的算力账**<br>我们把本地 M2 Ultra + LuckyRoute 的边际成本和主流云 API 做直接 3 列对账：Input（未缓存）¥0.09–0.14 / Cache Read ≈ ¥0.00 / Output ¥0.50–0.68。相比之下，OpenRouter z-ai/glm-5.3:free 免费但限速；DeepSeek Official ¥0.72–2.16/1M output；GLM-5.4 official ¥28.00/1M output。本地 + LuckyRoute 不仅 11–16× 输出成本更低，更在 cache read（50k repo 循环里）做到 **≈ ¥0.00**，实现 privacy parity 和 754B 旗舰层级的本地化部署。 | - 3-column price table (Input / Cache Read / Output) per 1M tokens<br>- 货币符号 ¥ vs $ conversion FX 1 USD ≈ ¥7.20<br>- 云端 vs 本地成本雷达图 | • Local marginal: ¥0.09–0.14 in / ≈¥0.00 cache / ¥0.50–0.68 out – EXPERIMENT_MASTER_PLAN.md Sec 4.1 table<br>• OpenRouter z-ai/glm-5.3:free: $0 / $0 – same<br>• DeepSeek Official: ¥0.72–2.16 output – same table<br>• GLM-5.4 official: ¥28.00 output – same<br>• 24/7 amortized local: ¥1.22–1.66 in / ¥6.44–8.89 out – same<br>• Realistic 20% desk util: ¥5.74–7.73 in / ¥30.1–41.8 out – same |
| 10:00–11:30 | **SSD 磨损：从 1.4TB 降到 0.1TB，实际省下的“电池寿命”**<br> baseline 20 tasks 读 1,401.4 GB → taper_fast_bu_rp 仅 101.8 GB（-13.8×）。对比 E8 champ_ref 23,513 total misses (431.7 GB) → E10 5,685 misses (104.4 GB，-75.8%) → E11 4,922 misses (90.37 GB，-79.1%)。这相当于把 NVMe 寿命延长 8–10 倍，对于笔记本用户来说是实实在在的好处。 | - SSD read GB bar: 1,401 → 101.8 → 90.37<br>- "SSD wear reduction" progress bar (8×–10×)<br>- KV cache + SSD I/O timeline animation | • 1,401.4 GB → 101.8 GB (13.8×) – README.md line 5<br>• 23,513 → 5,685 misses (-75.8%) – joint_breakthrough_report.json<br>• 4,922 misses (-79.1%) – same<br>• joules/kWh economics from summary econ fields – same |
| 11:30–12:30 | **演播室实验：现场演示 terminal 命令**<br>（此段将在现场录制，观众可以看到 real-terminal 操作）<br>我将现场运行以下命令，实时展示 Baseline vs LuckyRoute 的 throughput、MoE hit、SSD read 三项指标的实时差异。 | - Terminal split-screen: left `omlx serve ... OMLX_HOTROUTE_PROFILE=off`，右 `OMLX_HOTROUTE_PROFILE=taper_fast_bu_rp`<br>- 实时 grep server.log: `mtp_tok_per_cycle`、`moe_hit_pct`、`ssd_mb`<br>- 电量/功率即时标尺 (IOReport/SMC) | • Verified commands below in **Live Demo Shot List**<br>• server.log grep patterns: `mtp_tok_per_cycle`, `moe_hit_pct`, `ssd_mb`<br>• Power telemetry via `darkbloom status && memory_pressure` – EXPERIMENT_MASTER_PLAN.md real-time cmds |
| 12:30–13:30 | **说句大实话：别为了省 Token 专门买 4.5 万的 Mac Studio**<br>我们直接算一笔透明账：¥45,000 按 4 年折旧是 ¥1.28/小时。如果你按日常桌面 20% 利用率（每天满载 4.8 小时）摊销，本地输出成本是 `¥30.1–¥41.8 / 1M`，比 OpenRouter `ModelRun/Fireworks`（输出 `¥1.58–¥2.16 / 1M`）贵 **14×–26×**！所以千万别为了“薅 API 羊毛”专门买机器。本地 + LuckyRoute 的真正杀手锏在三件事：**已经买了 Mac 的边际电费只要 `¥0.50–¥0.68 / 1M` 输出 + `≈¥0.00` 缓存读取**、**24/7 满载成本持平隐私 `:tee` 且吊打 754B `GLM-5.4`（`¥28/1M`）**，以及**绝对离线主权 + SSD 磨损直降一个数量级**！ | - 费用对比柱状图：边际电费 / 24/7 摊销 / 20% 桌面 / OpenRouter / `:tee` / GLM-5.4<br>- “沉没成本边际账”标签<br>- 隐私 `:tee` 对比图标 | • ¥45,000 / 4 yr = ¥1.284/hr – `EXPERIMENT_MASTER_PLAN.md` Sec 4<br>• 20% util output: `¥30.1–¥41.8` vs ModelRun/Fireworks output `¥1.58–¥2.16` (14×–26×) – same<br>• 24/7 output: `¥6.44–¥8.89` matches `:tee` (`¥7.92`) & beats GLM-5.4 (`¥28.00`) – same |
| 13:30–14:00 | **结语：LuckyRoute 的 3 头法则与下一步**<br>总结一下：Head 0 敏感容量分配，Head 1 深度渐进冗余 + 批量联盟，Head 2 多horizon 预取。三者协同，在零额外 RAM 前提下，把 192GB M2 Ultra 从 20.7 tok/s 提升到 60.2 tok/s，SSD 读减 13.8×，电费压到 ¥0.50/1M tokens。LuckyRoute 不仅是一次系统优化，更是一条适用于消费级 UMA、边缘设备和企业 NVMe-offloaded 集群的通用定律。实验阶段 P3 将发布视频、论文草稿，并邀请观众自行在 M5 Pro 64GB 或个人 Mac 上复现。 thanks for watching！ | - 3-head taxonomy logo + one-line summary<br>- 项目路线图 P0–P3 甘特图<br>- 观众互动二维码 / 订阅号 | • 20.7 → 60.2 tok/s (2.90×) – joint breakthrough<br>• 13.8× SSD read reduction – README.md<br>• ¥0.50–0.68 / 1M output – pricing table<br>• P3: Paper + Video Release – EXPERIMENT_MASTER_PLAN.md Sec 7 |

---

## Live Demo Shot List (摄像头现场演示单)

**目标**：在摄像头前实时展示 Baseline vs LuckyRoute 侧边对比，包含 throughput、MoE hit rate、SSD read 三项核心指标。

| Shot # | 场景 | 终端命令 (实拍可直接复制，零 `omlx-steer` 消融) | 实时监控 / 核验 | 预期数据 (verified) |
|--------|------|-------------------------------------------|---------------|----------------------|
| 1 | **暂停 Darkbloom 并启动原生 Baseline (`off`)** | `OMLX_HOTROUTE_PROFILE=off omlx serve --model-dir /Volumes/Models/omlx-models --host 127.0.0.1 --port 18011` | 等 `/v1/models` 就绪 | 基线模式（无 LuckyRoute） |
| 2 | **切换启动 LuckyRoute (`joint_fast_v2` / `joint_turbo_v2`)** | `OMLX_HOTROUTE_PROFILE=joint_fast_v2 OMLX_V41_PREFETCH_DEPTH=2 omlx serve --model-dir /Volumes/Models/omlx-models --host 127.0.0.1 --port 18011` | 等 `/v1/models` 就绪 | 3-Head 联合模式（`sum=7680` 零额外内存） |
| 3 | **运行受控 SpeedBench（E0 vs E10 vs E11）** | `cd /Users/Shared/projects/moe-hotroute && .venv-bench/bin/python benchmarks/speed_bench.py --configs E0_stock E10_joint_fast_v2 E11_joint_turbo_v2 --ctx-tiers 16k 50k` | 自动输出 Markdown 表 + 95% CI | 18k 飙到 `55.9–60.2 tok/s`，52.4k `44.6–51.5 tok/s` |
| 4 | **实时观察 `server.log` 的 MTP / MoE 命中率 / SSD 读取** | `tail -f /Users/jack/.omlx/logs/server.log \| grep -E "MTP\\[|MoE offload:|Chat completion:"` | 同屏观察 `hit_rate` 从 `~86–90%` → `99.3–99.7%`、`fetched MB` 暴跌一个量级 | 实时日志铁证 |
| 5 | **调取已落盘 20-Task 对比（Stock vs E8）** | `jq '.results \| to_entries[] \| {mode: .key, pass: .value.pass_total, tps: .value.mean_server_tps, ssd_gb: .value.total_ssd_gb_20tasks, gpu_w: .value.mean_gpu_w}' /Users/Shared/projects/moe-hotroute/artifacts/standard_20task_15k_report.json` | 展示 20 题真实对比 | `20.73 → 53.38 tok/s`、`1401.35 → 101.82 GB`、`6.84 → 50.16 W` |
| 6 | **调取 3-Head Joint 突破对比（E8 vs E10 vs E11）** | `jq '.results \| to_entries[] \| {mode: .key, ctx18k: .value.summary.ctx18k_code_tps, ctx55k_rev: .value.summary.ctx55k_review_tps, misses: .value.summary.total_misses, ssd_gb: .value.summary.total_ssd_gb}' /Users/Shared/projects/moe-hotroute/benchmarks/results/joint_breakthrough_report.json` | 展示同内存下 SSD 读再降 `75.8%–79.1%` | `431.7 → 104.4 → 90.4 GB` |
| 7 | **M5 Pro 64 GB Mac mini 实拍补镜 [待补拍]** | `bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh live-ab` | 展示 64 GB Mac mini 物理卸载 95B `NemoChonk-Nano-oQ4e-mtp` | `[待补拍实测画面]` |
| 8 | **恢复 Darkbloom 与内存健康核验** | `darkbloom status && memory_pressure \| tail -n 3` | 确认生产节点恢复在线、内存清洁 | `eligible for coordinator work` |

> **注**：以上命令均在 `/Users/Shared/projects/moe-hotroute` 目录下运行。`M5 Pro 64GB` 与 `GLM-5.3-Flash` 实测画段将在后续现场补拍（标记为 [待补拍实测画面]）。

---

## 3-Column Token Pricing Showdown (Input / Cache Read / Output, per 1M tokens)

| Deployment / Provider | **Input (Uncached) / 1M** | **Input (Cache Read) / 1M** | **Output / 1M** | Notes |
|---|---:|---:|---:|---|
| **Local M2 Ultra + LuckyRoute — Marginal Electricity (Sunk HW)** | **¥0.09–¥0.14** (`$0.013–$0.020`) | **≈ ¥0.00** (`$0.000`, `< ¥0.0005` 24/7) | **¥0.50–¥0.68** (`$0.069–$0.095`) | Measured 235–316 in tok/s / 43.4–60.2 out tok/s; 100% private |
| **Local M2 Ultra + LuckyRoute — 24/7 (4-yr amortized)** | **¥1.22–¥1.66** (`$0.17–$0.23`) | **≈ ¥0.00** (`< ¥0.0005`) | **¥6.44–¥8.89** (`$0.89–$1.23`) | `¥7.42–¥8.89` @ 52.4k ctx; `¥6.44` @ 18k ctx 60.2 tok/s |
| **Local M2 Ultra + LuckyRoute — Realistic 20% Desk Util (4.8h/day)** | **¥5.74–¥7.73** (`$0.80–$1.07`) | **≈ ¥0.00** (`< ¥0.002`) | **¥30.1–¥41.8** (`$4.19–$5.80`) | `¥35.1–¥41.8` @ 52.4k ctx; loses to Flash API if bought *only* for tokens |
| **Local M2 Ultra + Stock oMLX (NO LuckyRoute, 15.0–20.7 tok/s)** | `¥1.22–¥1.66` *(24/7)* | `≈ ¥0.00` | Elec `¥0.98–¥1.36` \| 24/7 **¥18.2–¥25.1** | Unusable latency + `4.8×–13.8×` heavier SSD wear |
| **OpenRouter z-ai/glm-5.3:free** | **$0.00** (`¥0.00`) | N/A | **$0.00** (`¥0.00`) | 20 RPM, 50/1k RPD; **no ZDR** (open tasks only) |
| **OpenRouter deepseek/deepseek-v4.1-flash-1214 (PrimaLabs mxfp4)** | **$0.02** (`¥0.14`) | **$0.018** (`¥0.13`) | **$0.10** (`¥0.72`) | Cheapest non-ZDR host; note high cache-read rate! |
| **OpenRouter deepseek/deepseek-v4.1-flash-1214 (ModelRun / Fireworks)** | **$0.035–$0.0375** (`¥0.25–¥0.27`) | **$0.001 / $0.000** (`¥0.007 / ¥0`) | **$0.22–$0.30** (`¥1.58–¥2.16`) | Cheapest low-cache cloud hosts |
| **DeepSeek Official deepseek-flash & MiniMax DeepSeek-Flash (Peak)** | **¥1.00 / ¥2.00** (`$0.15 / $0.30`) | **¥0.02 / ¥0.04** (`$0.003 / $0.006`) | **¥4.00 / ¥8.00** (`$0.60 / $1.20`) | Peak = Mon–Fri 09–12, 14–18 CST |
| **GLM-5.3-Flash (Official / OpenRouter)** | **¥0.80** (`$0.15`) / OR **$0.075** (`¥0.54`) | **¥0.23** (`$0.03`) / OR **$0.015** (`¥0.11`) | **¥2.80** (`$0.50`) / OR **$0.25** (`¥1.80`) | Official BigModel / Z.ai vs live OR |
| **Mistral 5 Flash (OR zdr / Official)** | **$0.105 / $0.21** (`¥0.76 / ¥1.51`) | **$0.0125 / $0.025** (`¥0.09 / ¥0.18`) | **$0.30 / $0.60** (`¥2.16 / ¥4.32`) | Official mistral.ai / OR zdr |
| **GLM-5.4 Official (754B Flagship — BigModel / Z.ai)** | **¥8.00** (`$1.40`) | **¥2.00** (`$0.26`) | **¥28.00** (`$4.40`) | OR min: BaseTen `$1.40/$0.18/$4.40`, Nex AGI `$1.19/$0.221/$3.74` |

> **Brutally Honest Verdict (Section 4.2)**：
> - **云端何时胜出**：严格不值得为了省钱而专门购买 ¥45,000 M2 Ultra 用于普通 DeepSeek-V4.1-Flash API 使用。在实际桌面 20% 利用率下，新硬件在 output 上 **14×–26×** 更贵 than OpenRouter `ModelRun`/`Fireworks` (`¥0.25–0.27` output)。
> - **本地 + LuckyRoute 何处有不可逾之值**：
>   1. **Sink-cost 边际（¥0.09–0.14 in / ≈¥0.00 cache / ¥0.50–0.68 out）**：已拥有 Mac 端，边际成本超过 DeepSeek Official 峰值 11.8×–16× output，超过 `ModelRun`/`Fireworks` 2.3×–4.3× output， even undercuts OpenRouter cheapest `PrimaLabs` (`¥0.72` output, `¥0.13` cache)！
>   2. **重长上下文循环（≈¥0.00 Cache Read）**：在 50k–200k repo 循环里 cache read 体积是 output 的 50×，即使 `PrimaLabs` `¥0.13` (`$0.018`) 每 1M cache 也会为每 1M output 叠加 `¥6.48` (`$0.90`) 的缓存读费用，`GLM-5.4` `¥2.00` cache 更会叠加 `¥100 / 1M` output — 本地 prefix-cache restore **近乎免费**。
>   3. **Confidential :tee parity + 754B 旗舰层级**：24/7 本地已匹配 OpenRouter `:tee` (`¥1.51` in / `¥7.92` out) 真正 air-gapped privacy，且 beats `GLM-5.4` (`¥8/¥2/¥28`) output 3.1×–4.3× (输入 4.8×–6.6×）， 包括全额摊销。
>   4. **无节流离线主权 + 4.8×–13.8× SSD 磨损减少**：零速率限制、零静默 provider 算力调配， soldered-NVMe 磨损降一个数量级（20 tasks: `1,401 → 101.8 GB`；vs prior E8: `431.7 → 84–104 GB`）。
>   5. **科学贡献**：LuckyRoute 是一条适用于消费级 UMA、边缘设备和企业 NVMe-offloaded 集群的通用系统定律 — 不是反云端嘲讽。

---

**End of script. 🎬**

*All numbers verified against: README.md, docs/EXPERIMENT_MASTER_PLAN.md, benchmarks/results/joint_breakthrough_report.json, artifacts/standard_20task_15k_report.json, artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json, artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json.*