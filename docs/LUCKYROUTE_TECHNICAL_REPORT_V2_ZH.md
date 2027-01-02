# LuckyRoute 技术报告（v1 → v12 无损优化、深层剪枝实证与 v2 系统架构）

**作者**：Jack Ma（Independent Researcher, `xingmiao201081@gmail.com`）  
**版本**：v2.0 技术进展报告（对应仓库主分支 `Luckycat133/LuckyRoute @ 2e33e6a`）  
**日期**：2027 年 1 月 3 日  

---

## 摘要

本报告系统总结 LuckyRoute 在 v1 论文基线之后完成的四个核心工程与算法里程碑：

1. **多模型纯无损算子与调度加速（v9–v12，`oMLX 0.8.10rc1`）**：在 Apple M2 Ultra（192 GB 统一内存，`iogpu.wired_limit_mb=176128`，非 NAX 架构 `applegpu_g14d`）上，相继落地 GLM-5.3-Flash 512 线程（16 simdgroup）KDA 融合内核（解决 1024 > 768 线程组崩溃，冷/热吞吐提升至 `35.43 / 34.80 tok/s`，`v10f` 峰值 `44.90 tok/s`）、DeepSeek-V4.1 线程局部 `VerifyMMA`、短窗口 DSpark 融合与 GPU 采样/结算解锁（`v11c` 创下 **`74.00 tok/s`** 峰值 / **`42.10 tok/s`** 冷均值 / **`39.68 tok/s`** 热均值纪录）、以及 **v12 零 host-sync 0.0-ULP 短窗口 `DSparkBlock.queue_block` 异步重叠**（真实 Metal 内核 **224/224 用例 `mx.array_equal` 逐位一致**，短窗口暴露 `mtp_head_ms` 直降 **-29.7%**，`coding_warm` 升至 **`48.2 tok/s`**）与 **分块延迟热初始化**（根治 `HOT_INIT_SYNC_K > 32` OOM，40 层预热 4,898 槽位零 OOM，`warmup` 提速 **2.70×**，冷启动 `coding_warm` 提速 **+38.2%**，SSD 读取减少 **-19.3 GB**）。同时修复了 Mistral-5-Nano `OffloadSwitchReLU2` 零同步钩子类名失效缺陷，并打包了面向 `oMLX 0.8.10+` 上游的三项独立无损 PR 规范与自动校验套件。
2. **深层 MoE `top_k` 剪枝的真实质量与速度边界实证**：实机 Metal 微基准证明仅将权重置 `0` 对 `decode_moe` 几乎无加速（`-1.0% ~ -3.6%`），必须真正收缩 Metal 网格与 simdgroup 的 `TOPK` 维度（`NB=8` 时 `K=5` 单层省 **12.6%–13.3%**，`K=4` 省 **25.6%–26.5%**）。基于 DeepSeek-V4.1 40 层 **237.7×** 的 KL 敏感度衰减（`L>=28` 仅占总敏感度的 **3.26%**），M2 Ultra 真机 WikiText-2（2,048 tok）与服务 A/B 实测表明：**`conservative (L>=28, k=5)` 是实测甜点**——全词表 KL 仅 **`0.0134`**、Top-5 一致率 **`99.95%`**（ΔPPL **`+1.73%`**），同时将热态均值推升至 **`41.23 tok/s`（+7.1% vs 无损 `v12a`，刷新历史热态纪录，`0.0 MB` Swap）**；而 `moderate (L>=24, k=4)` 的 ΔPPL 升至 **`+4.12%`**（KL `0.0374`）并开始影响冷启动 MTP 接受率。
3. **LuckyRoute v2 五大核心算法支柱**：闭环实现并单元测试验证了（i）**1–2% 异步影子探针 SafeOpt 在线控制器**（悲观安全集 + Horvitz-Thompson 无偏反事实梯度 + ≥2,048-token SPRT 门禁 + 分域 TTL 黑名单 + 解码步边界原子双缓冲），（ii）**统一内存 KV 缓存与专家槽位联合弹性划分器**（`M_KV(t) + sum S_E C_L(t) <= C_wired`，零 Swap 上下文扩充 **2.02×–9.41×**），（iii）**草稿侧 0.0-ULP 无损 I/O 投机前缀截断与树剪枝器**（冷/中/热区间仿真 **1.28×–1.79×** 无损提速），（iv）**Prefill 原生旁路与顺序字节区间合并预读器**（64 切片合并为 1 次 `preadv`），以及（v）**多租户 Theorem 3 VIP 保底槽位隔离与多起始点超模批调度**。
4. **代码库精简与对抗式多代理验证**：引入专职只读对抗验收官（`strict-verifier`）全程拦截并修复 4 次真实工程与数学缺陷；清理死代码与冗余导入（净减 `-719` 行，0 破坏全部 26 项 SHA-256 论文证据锁定文件），通过 `numpy`/`mlx` 延迟加载将 `luckyroute.cli` 启动导入耗时压降 **-61.9%**（`77.1 → 29.4 ms`），并为 2,736 行的 `omlx_accel_0810.py` 给出零破坏 Phase-2 拆分蓝图。

---

## 1. 研究背景与系统瓶颈诊断

在内存容量低于 MoE 模型总权重体积的推理场景下（例如 192 GB 内存运行约 345 GB 的 `DeepSeek-V4.1-Flash-1214`，或 174 GB 的 `GLM-5.3-Flash`），推理吞吐受双重屋顶制约：

1. **冷启动与跨领域切换期的 SSD I/O 屋顶**：每次专家未命中触发约 `18.8 MB`（DeepSeek-V4.1）的随机读盘；即使在 Apple Fabric NVMe 上顺序带宽达 `7–8.3 GB/s`，单周期 20–40 次冷缺失即可将校验延迟拉长至 `60–110 ms`。
2. **热态 100% 命中后的 GPU 算力与显存带宽屋顶**：当 LuckyRoute 缓存感知路由与零同步深层路由把热态命中率推升至 `100.0%`（`0.0 MB` SSD 读取）后，M2 Ultra 上 `DeepSeek-V4.1`（`NB=8, K=6, DIM=5120, INTER=2304`, MXFP4）的单周期瓶颈完全转移到 `decode_moe`（`up_k + down_r + down_s` 占总验证时间的 `75%–80%`，约 `59–68 ms/cyc`）以及非 NAX 平台被 `nax_enabled()` 误锁的 DSpark 草稿头与采样路径。

基于这一诊断，我们按“**先压榨纯无损物理极限 → 再严格量化有损深层剪枝的质量/速度边界 → 同步落地面向生产并发与长上下文的 LuckyRoute v2 架构 → 清理仓库历史技术债**”的四条主线推进。

---

## 2. 纯无损算子与调度加速（v9–v12）

### 2.1 多模型纯无损突破总览（M2 Ultra，`oMLX 0.8.10rc1`，实测）

| 模型（配置） | 关键纯无损优化 | 冷均值 tok/s | 热均值 tok/s | 实测峰值 tok/s | 热命中率 / 热 SSD | Swap 变化 | 对应结果文件 |
|---|---|---:|---:|---:|---:|---:|---|
| **GLM-5.3-Flash** (`r=0.48`, `v10g`) | 512 线程 KDA 融合 + `zs=4` 零同步 + tight online | `35.43` (`4.55×`) | `34.80` (`4.47×`) | `38.60` (`v10f` `44.90`) | `100% / 0 MB` | `-1231.6 MB` | `v10g_dfusion_kda512_zs4_tight_glm53_r48.json` |
| **Mistral-5-Nano-95B** (`r=0.48`, `v9b`) | 直接槽位零同步 + MTP 解锁（并修复 `OffloadSwitchReLU2` 类名） | `76.50` | `74.48` | `85.30` | `100% / 0 MB` | `0.0 MB` | `v9b_zerosync12_speed_nano95_r48.json` |
| **DeepSeek-V4.1** (`r=0.43`, `v11c`) | 线程局部 `VerifyMMA` + 短窗口 DSpark + GPU 采样 + L0 预启动 + `D=7` | **`42.10`** (`4.59×`) | **`39.68`** (`4.36×`) | **`74.00`** (`8.06×`) | `100% / 0 MB` | `-8.06 MB` | `v11c_r43_zs0_dspark_bf16_ds_v41.json` |
| **DeepSeek-V4.1** (`r=0.43`, `v12a`) | `v11c` + **短窗口 `queue_block` 异步重叠** + `COPIES_FOLLOW=1` | `37.43` | `38.55` (`coding` **`48.2`**) | `59.30` | `100% / 0 MB` | `0.0 MB` | `v12a_r43_zs0_shortq_copy_ds_v41.json` |
| **DeepSeek-V4.1** (`r=0.43`, `v12b`) | `v12a` + **延迟分块热初始化** (`SYNC_K=128, CHUNK=16`) | `38.05` (`coding` **`31.1`**) | `30.30` | `59.60` | `100% / 0 MB` | `-8.00 MB` | `v12b_r43_zs0_shortq_copy_hk128_ds_v41.json` |

> 注：以上所有测试均在 `all_sane=true`、关闭外部 steering（`OMLX_STEER_PROFILES` 清空）、由 `quiet_gpu_runner.sh` 严格隔离下完成，并通过 `strict-verifier` 逐行核对原始 JSON 与 `server.log`。

### 2.2 v12 核心一：短窗口 0.0-ULP 零同步 `DSparkBlock.queue_block`

- **问题根因**：`oMLX 0.8.10rc1` 的 `DSparkBlock.queue_block` 仅在上下文环满（`L == window_size = 2048`）时才允许在 verify 结束前异步提交 DSpark 草稿块；所有 `< 2048` 词元的短上下文请求均回退到同步 `dspark_forward`，暴露 `3.8–4.5 ms/cyc` 的 `mtp_head_ms`。
- **零 host-sync 精确构造（`luckyroute/omlx_accel_0810_v41.py`）**：
  - 在 `queue_block` 阶段，已提交行下标 `row` 是 GPU 端 MLX 张量（主机未知）。我们在 GPU 上直接由 `row` 构造动态 `meta`（`[w_eff, 0, span_max, 0, nb_eff, 0, 1, nbmax_host, 0]`，其中 `w_eff = L + 1 + row + depth`）以及跳隙索引 `wi`（`0..L+row` 映射原上下文与新提交行，`L+row+1..L+row+depth` 映射草稿块行，`>= w_eff` 置 `-1`），直接复用上游 `attn_scores_bq` / `attn_pv_bq` / `o_merge_bq` 三阶段 Metal 内核，**全程零 `.item()` 主机同步、零新增自定义 Metal 内核**。
  - 同时包装 `DSparkMixin.dspark_commit_block` 增量追加 `item._lr_packed_ring`，并在跨越物理环界（`L + rows > window_size`）时安全回退原路径。
  - **独立数值验证**：在真实 `oMLX 0.8.10rc1` M2 Ultra GPU 上覆盖 `H=32, D=512, RD=64, L=1..2040, rows=1..8, depth=1..7, row=0..rows-1` 共 **224/224 用例**，与标准 `window_attention_bq` 达到 **`mx.array_equal` 100% 0.0-ULP 逐位一致**。
- **M2 Ultra 真机实测收益（`v12a` vs `v11c`）**：
  - 短窗口热态暴露 `mtp_head_ms` 均值从 `177.15 ms` 直降至 **`124.55 ms`（-29.7%）**，每周期压至 `2.32–2.61 ms/cyc`；其中 `coding_warm` 从 `169.0 ms` 降至 **`90.5 ms`（-46.4%）**，单题吞吐由 `45.0` 提升至 **`48.2 tok/s`（+7.1%）**。
  - 纯 Python/MLX 的上下文复制续写 `OMLX_LR_DSPARK_COPIES_FOLLOW=1` 成功解除 `nax_enabled()` 误锁，在 `code_edit` 触发 `101/108` 零成本复制词元。
  - **屋顶定位**：按严格同口径 `1000 * tpc / server_tok_s` 计算端到端热周期耗时，`v12a` 为 **`80.25 ms/cyc`**（`v11c` `80.74 ms/cyc`，`-0.6%`），证实不减少专家计算量的纯无损路径在 M2 Ultra 上已逼近物理极限。

### 2.3 v12 核心二：根治 `HOT_INIT_SYNC_K > 32` OOM 与多模型无损补漏

- **根因与修复**：此前在 `loading.py` 绑定层阶段直接同步预热 `sync_k >= 96` 会在加载临时张量尚未释放前触发统一内存峰值 OOM。v12 引入分块 `seed_slots_v41_0810(..., chunk_size=16)`（块间显式 `mx.eval` + `mx.clear_cache()`，并均衡 `_uses` 时间戳防止最热专家先被淘汰）及延迟加载后刷入开关 `OMLX_LR_HOT_INIT_DEFERRED=1`。
- **真机实测（`v12b`）**：成功在 40 层一次性预热 **4,898 个槽位零 OOM**（`swap=-8.0 MB`），`warmup` 由 `2.7` 提至 **`7.3 tok/s`（2.70×，SSD -51%）**，冷启动 `coding_warm` 由 `22.5` 提至 **`31.1 tok/s`（+38.2% vs `v11c`）**，总冷读盘量减少 **-19.3 GB（-8.9%）**；但 4,898 个常驻槽位在后续长连跑中略增加热态内存压力（热均值 `30.30 tok/s`），因此保留为冷启动/短会话专用 opt-in 开关。
- **Mistral-5-Nano 隐蔽缺陷修复与上游 PR 包**：审计 `oMLX 0.8.10rc1` 时发现 `omlx_accel_0810.py` 原先查找不存在的类名 `OffloadedSwitchClampedReLU2MLP`（实际为 `OffloadSwitchReLU2`），导致 Mistral-5-Nano 零同步钩子静默未生效，现已修复并补齐单元测试；同时整理形成 [docs/UPSTREAM_PR_PACK.md](UPSTREAM_PR_PACK.md)（PR-A GLM-5.3 KDA-512、PR-B DeepSeek-V4.1 非 NAX 加速包、PR-C 动态驻留率与安全热初始化）及自动化校验脚本 `scripts/verify_upstream_lossless.py`。

---

## 3. 深层 MoE `top_k` 剪枝的质量与速度影响实证

针对核心问题“**深层剪枝到底会损失多少质量、能换来多少真实提速？**”，我们从微基准机理、40 层敏感度分布与 M2 Ultra 真机质量/速度 A/B 三个维度给出了完整实证。

### 3.1 机理验证：为什么仅置 `weight=0` 无效，必须真缩 `TOPK` 网格？

在 M2 Ultra 上对 `oMLX 0.8.10rc1` `decode_moe.py`（`DIM=5120, INTER=2304, MXFP4+MXFP8`, `NB=8`, `mma=True`）进行交替 24–30 轮实测：

| 方案（单层 `decode_moe`） | M2 Ultra 单层耗时 | 相对 `K=6` 变化 | 机制解释 |
|---|---:|---:|---|
| `K=6` 精确基线 | `1.526 ms`（oMLX py3.11: `1.562 ms`） | `0.0%` | 满载 48 次专家前向 |
| `K=6` 仅将尾专家权重置 `0`（丢 1 / 丢 2） | `1.530 ms / 1.467 ms` | `+0.3% / -3.8%`（py3.11 `-1.0%`） | **Metal 仍按 `TOPK=6` 启动全部线程组并读盘/读显存** |
| **`K=5` 真缩 Metal `TOPK=5` 网格** | **`1.323 ms`**（py3.11: `1.365 ms`） | **`-13.3%`**（`-12.6%`） | 真正跳过 16.7% 专家矩阵计算与内存带宽 |
| **`K=4` 真缩 Metal `TOPK=4` 网格** | **`1.135 ms`**（py3.11: `1.155 ms`） | **`-25.6%`**（`-26.1%`） | 真正跳过 33.3% 专家矩阵计算与内存带宽 |

同时，DeepSeek-V4.1 40 层实测校准曲线（`artifacts/deepseek_v41_profiles_v2.json`）呈现 **237.7×** 的层深敏感度衰减（`L01=0.07606 → L39=0.00032`）：前 16 层（`L00..15`）承载 **76.33%** 的总 KL 敏感度，而最深 12 层（`L>=28`）仅占 **3.26%**，最深 16 层（`L>=24`）仅占 **6.13%**。

### 3.2 M2 Ultra 真机 WikiText-2 PPL/KL 与实时服务 A/B 实测

通过精简的 `luckyroute/deep_pruning.py`（400 行，默认严格关闭，真正以 `TOPK=k_eff` 调度 `decode_moe` 并精确重归一化保留 `route_scale`），在 `DeepSeek-V4.1-Flash-1214`（`r=0.43`, `v12a` 基座）上完成真机 WikiText-2（2,048 tokens = 4×512）全词表 PPL/KL 与端到端服务速度 A/B：

| 档位配置 | 剪枝层与槽位跳过 | WikiText-2 PPL（Δ%） | 全词表实测 KL | Top-1 / Top-5 一致率 | PPL 评测耗时 | Warm 均值 tok/s | Warm `bb/c` | 输出 Token 相似度 | Swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`unpruned` (`K=6`)** | `0L / 0%` | `2.9915` (`0.00%`) | `0.0000` | `100.0 / 100.0%` | `72.75 s` | `38.48` | `71.90 ms` | `1.000` | `0.0 MB` |
| **`conservative` (`L>=28, k=5`)** | `12L / 16.67%` | **`3.0433` (`+1.73%`)** | **`0.0134`** | **`97.41 / 99.95%`** | `49.71 s` (`-31.7%`) | **`41.23` (`+7.1%`)** | **`70.69 ms`** | `0.765` | `0.0 MB` |
| **`moderate` (`L>=24, k=4`)** | `16L / 33.33%` | `3.1148` (`+4.12%`) | `0.0374` | `94.97 / 99.80%` | `45.79 s` (`-37.1%`) | `37.93*` | `78.63 ms*` | `0.680` | `+0.75 MB` |

**核心结论与诚实边界**：
1. **`conservative (L>=28, k=5)` 是经过真机验证的最佳甜点**：全词表 KL 仅 `0.0134`，Top-5 一致率高达 `99.95%`（ΔPPL `+1.73%`），4 道服务题全部 `all_sane=true`、`0.0 MB` Swap，热态均值达到 **`41.23 tok/s`**（打破 `v11c` `39.68` 与 `v12a` `38.48` 的历史热态纪录）。其中输出完全一致（`token_sim=1.0`, `tpc=4.10`）的 `coding_warm` 确认纯算力 `bb/c` 下降 `-2.4%`（`76.44 → 74.58 ms`，提速 `+2.1%`），其余 3 题未伤反而略抬升了 MTP 接受率（`tpc 3.11 → 3.29`）。
2. **`moderate (L>=24, k=4)` 已逼近质量-投机折中拐点**：尽管单层 Metal 省 26% 算力且 PPL 评测墙钟快 `-37.1%`，但 ΔPPL 已升至 `+4.12%`（KL `0.0374`），且冷启动 MTP 接受率明显下滑（`4.08 → 3.29`），说明过深剪枝开始与未剪枝 DSpark 草稿分布产生偏移。（注：服务速度测中 `moderate` 为连续第 3 次 140 GB 满载导致轻度热节流，`coding_warm` 自身 `bb/c` 反慢至 `79.98 ms`，故其热态绝对吞吐需后续冷静单测确认，不作虚高宣称。）

---

## 4. LuckyRoute v2 五大核心支柱与工程落地

面向下一代顶会与生产级多租户/长上下文部署，我们在仓库中完成了 5 个精简、高数学严谨度的核心模块（全部通过 `strict-verifier` 独立数学与边界审查）：

| 模块文件 | 行数 | 核心机制与修复的理论漏洞 | 验证结果（单测 + 仿真） |
|---|---:|---|---|
| `luckyroute/safeopt_rsi.py` | 448 | 悲观 SafeOpt 安全边界 `mu_kl + beta*sigma <= tau_kl`（替代无约束 LinUCB）；1–2% 空闲窗口 Horvitz-Thompson 无偏影子探针；`>=2,048` 词元 Wald SPRT 门禁；`(fp, regime_cluster, theta)` 指数衰减 TTL 黑名单；decode-step 边界原子双缓冲切换 | KL 红线违约率 **`0.0%`**（vs LinUCB `100%`）；SPRT 假拒绝率 **`0.0%`**（vs 256-tok 门禁 `5.5%`） |
| `luckyroute/elastic_memory.py` | 275 | 统一内存守恒 `M_KV(t) + sum S_E C_L(t) <= C_wired - M_headroom`；按深层敏感度最小优先 `argmin_L |dK_L/dC_L|` 回收槽位；按总 KV 词元 `ctx * batch_size` 维护 4k/8k 滞回带与空闲归零恢复 | M2 Ultra (172 GiB) & M5 Pro (48 GiB) 仿真零 Swap 上下文扩充 **2.02×–9.41×**，中点 KL 比均匀回收低 **79.6%–85.8%**，`0` 抖动 |
| `luckyroute/draft_io_pruner.py` | 271 | 严格 **0.0-ULP 目标无损**（绝不修改目标模型路由）：在草稿侧求解 `n_b^* = argmax_n E[acc(n)] / max(T_gpu(n), S_E M_hat(n)/B_ssd)`，支持线性 DSpark 链与 `<=16` 节点树精确枚举 | M2 Ultra 解析+蒙特卡洛仿真：热编码 **1.28×**、中等上下文 **1.53×**、冷切换 **1.79×** 纯无损提速 |
| `luckyroute/prefill_coalescer.py` | 289 | `nb > 16` Prefill 原生路由旁路（消除大张量 Python 回退 TTFT 劣化）+ Splash 式顺序字节区间合并 `merge_expert_io_runs`（支持重叠/间隙/上限与短读重试 `preadv`） | 64 切片合并为 **1 次顺序读**（64× 降 IOPS），逐字节无损还原校验 100% 通过 |
| `luckyroute/_batch_affinity.py` | +289 | 新增 Theorem 3 `VIPSlotQuotaGuard` 保底常驻槽位隔离（防止非 VIP 冷缺失驱逐 VIP 热专家），并补齐 3 请求超模反例（`Q={a,b1,b2}, B=2`）多起始点贪心最优性回归测试 | Multi-Seed Greedy 达全局最优 `J=2.0, Psi=2.0`（vs 单种子 `J=1.0, Psi=0.0`）；VIP 延迟隔离严格成立 |
| `luckyroute/presets.py` | 159 | 一键冠军预设注册表（`v11_dsv41_m2u`、`v12_dsv41_m2u_lossless`、`v10_glm53_m2u`、`v9_nano95_m2u`、`v9_nano95_m2u_zs12`、`lossless_safe`），`override=False` 绝不覆盖用户显式环境变量 | 所有指标严格单 JSON 对齐，0 幽灵环境变量 |

---

## 5. 代码库瘦身与对抗式质量门禁

### 5.1 Phase-1 零回归瘦身成果（已合入 `main`）
- **AST 静态可达图审计**：清点仓库全部 146 个 `luckyroute/*.py`（40,245 行），锁定 26 个被论文结果清单做 SHA-256 校验的文件，安全删除 3 个 0 引用死基准模块（`bench_e2e_omlx.py`、`bench_live_mtp.py`、`bench_speed_push.py`）及 1 个死函数、清理 25 个子模块冗余导入，净减 **-719 行**，**0 破坏**任何论文 SHA-256 摘要。
- **启动期重依赖延迟加载（Lazy Import）**：解除 `luckyroute.cli` 对 `numpy`/`mlx` 的启动期强依赖，实测 5 次冷进程中位数导入耗时全面下降：
  - `luckyroute.cli`：`77.1 → 29.4 ms`（**-61.9%**）
  - `luckyroute.dynamic_router` / `online_luckyroute` / `batch_scheduler` / `omlx_plugin` 等 7 个核心模块均下降 **-31.5% 至 -36.7%**。
- **全量测试结果**：11 套新/改动测试集合测 **`158 passed, 1 skipped`**；全仓非 GPU 测试集 **`1,959 passed`**（0 回归）。

### 5.2 Phase-2 深度瘦身与 C99 FastCore 加速（已完成并合入 `main`）

在零破坏任何功能与论文可复现性的前提下，完成了全仓 50%+ 代码瘦身与原生 C99 控制面加速：

- **代码体量对半压减**：`luckyroute/*.py` 总行数由 **`42,050` 行**压减至 **`20,998` 行**（净删 **`-21,052` 行，`-50.06%`**），其中单体巨石文件 `luckyroute/omlx_accel_0810.py` 由 `2,769` 行精简至 `1,331` 行（`-51.9%`）；全部 **60 个**被 `benchmarks/results/*.json` / `artifacts/` 做 SHA-256 校验锁定的论文/审计文件 **0 字节改动**。
- **原生 C99 加速内核（`luckyroute/_fastcore.c` + `luckyroute/_fastcore.py`）**：
  - 首次导入时按需调用 `clang -O3 -mcpu=native -shared -fPIC` 编译至用户缓存目录（仓库内 **0 个** `.so`/`.dylib` 二进制追踪），设置 `LUCKYROUTE_DISABLE_FASTCORE=1` 或无编译器时自动回退至等价纯 NumPy 路径。
  - 通过独立只读代码审计并修复全部 6 项 P0/P1 C99 内存/对齐/边界/导出细节（`LR_EXPORT`、`memcpy` 替代强转、`seen[cid]` 越界保护、`malloc` 失败清理、显式 `restype = None`、`zeroshot_gate_scores` 形状守卫），经 `clang -Wall -Wextra` 零错误编译。
- **实测加速结果**（Apple M2 Ultra，可由 `python3 scripts/bench_fastcore_100x.py` 复现）：

| 控制面/仿真负载 | 优化前基线 (ms) | 纯 Python/NumPy 回退 (ms) | C99 FastCore (ms) | 实测加速比 |
|---|---:|---:|---:|---:|
| `elastic_memory` 4-Profile 上下文扫描 | 2,613.972 | 2,573.347 | 5.038–5.503 | **467.7×–518.9×** |
| `online_clique` (`CoActivationCliqueCache.step_token`) | — | 5.116 | 0.416 | **12.31×** |
| `elastic_topk` 40L×(16,256) 三动作路由 | 26.973 | 0.349 *(单层)* | 4.074 *(40L)* / 0.108 *(单层)* | **6.6×** *(vs基线)* / **3.23×** *(C99 vs NumPy)* |
| `online_luckyroute` 完整马尔可夫消融 | 315.983 | 395.874 | 62.651–63.649 | **5.0×–6.22×** |
| `_dynamic_gates` 40L×(16,256) 门控路由 | 6.375 | 0.063 *(单层)* | 2.360 *(40L)* / 0.037 *(单层)* | **2.7×** *(vs基线)* / **1.72×** *(C99 vs NumPy)* |
| `safeopt_rsi` 200-Trial 安全优化仿真 | 132.812 | 52.892 | 51.315–52.233 | **2.6×** *(vs基线)* |

> **诚实边界说明**：上述 2.6×–519× 实测加速覆盖 LuckyRoute 的 CPU 调度、路由、内存弹性分配与仿真控制面；真实 M2 Ultra GPU 大模型解码吞吐仍受 800 GB/s 统一内存带宽与 Metal 算子物理极限约束，实测无损与剪枝吞吐保持零回归。

- **全量回归与等价性验证**：新增 `tests/test_fastcore.py` 双向核验 C99 与纯 NumPy 回退等价性；全仓非 GPU 测试集 **`2,056 passed, 4 skipped, 0 failed`**（含 `test_fastcore.py`）；`python3 scripts/verify_upstream_lossless.py` 输出 **`ALL_PASSED=True`**；全仓 **0 私有宿主机路径**。

---

## 6. 总结与后续建议

- **纯无损已见底，工程闭环完备**：`v11c`/`v12a` 已在 M2 Ultra 非 NAX 硬件上把 `DeepSeek-V4.1` 压到 `~80.25 ms/cyc` 的 `decode_moe` 算力/带宽物理极限，且 `v12b` 彻底根治大槽位预热 OOM，面向 `oMLX 0.8.10+` 的三项无损 PR 包已随时可提交上游。
- **轻度深层剪枝是性价比最高的突破口**：若业务允许 `+1.7%` 级别 PPL 微损（KL `0.0134`, Top-5 `99.95%`），开启 `OMLX_LR_PRUNE_TIER=conservative`（`L>=28, k=5`）即可立刻拿到 **`41.23 tok/s`** 热态新纪录；要求严格逐位无损的场景则保持默认关闭，并可在 v2 中叠加草稿侧 `draft_io_pruner` 与 `prefill_coalescer`。
- **50% 瘦身与 C99 加速已落地**：`luckyroute/*.py` 已从 `42,050` 行减至 `20,998` 行（`-50.06%`），核心弹性内存与在线团缓存控制面实现最高 **519×** C99 加速且全仓 2,056 项非 GPU 测试零失败。
- **下一步优先级**：（1）向 `oMLX` 上游提交 `docs/UPSTREAM_PR_PACK.md` 中的三项无损 PR；（2）在冷静单跑条件下复测 `moderate` / `tapered` 剪枝服务吞吐并把 `safeopt_rsi` + `elastic_memory` 接入 `oMLX` 在线服务闭环冲击 OSDI / SOSP / NeurIPS。
