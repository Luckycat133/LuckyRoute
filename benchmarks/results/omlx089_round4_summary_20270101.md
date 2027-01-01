# `oMLX 0.8.9` Controlled Live Benchmark Summary (Apple M2 Ultra, 192 GB RAM)

- **Date**: 2027-01-01
- **Hardware**: `Mac14,14` (Apple M2 Ultra, 192 GB unified memory, 76 GPU cores, Apple Fabric internal NVMe)
- **Frozen Patch Bundle**: `luckyroute/_omlx089_patches/omlx089_bundle.json.gz` (`sha256=a182308207ebd949`, Cellar-free overlay via `luckyroute.omlx_accel_089`; Homebrew Cellar `oMLX 0.8.9` untouched 35/35 stock)
- **Hygiene**: `OMLX_STEER_PROFILES` strictly unset, zero steering, `temperature=0.0`, `seed=42`, isolated `--base-path` & `--paged-ssd-cache-dir`, wrapped in `scripts/quiet_gpu_runner.sh` with Darkbloom cleanly paused & restored (`Daemon: running`, 0 orphan `omlx` servers).

## 1. DeepSeek-V4.1-Flash-1214 (`r=0.48`, Engram SSD, `--memory-guard off`, Frozen `a182308207ebd949`)

All 6 arms had **0 prefill-evictions**, **`<= 0 MB` swap delta**, and **6/6 sane outputs** (independently verified PASS in board `#198`).

| Arm | JSON Artifact | Mean `tok/s` | vs Stock | `coding_warm` | `code_edit` | `topic_zh` | `prefix_suf` | `prime` TTFT | MTP `t/cyc` | Hit % | `cw` SSD | GPU W | Swap Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` (`0.8.9`) | `omlx089_r4_ds_stock.json` | **9.35** | 1.00× | 8.0 | 9.5 | 9.2 | 10.7 | 36.6s | 3.13 | 86.8% | 87.1 GB | 14.7 W | -16 MB |
| `lossless` | `omlx089_r4_ds_lossless.json` | **8.85** | 0.95× | 8.3 | 9.0 | 8.1 | 10.0 | 44.3s | 3.39 | 86.7% | 87.3 GB | 8.4 W | 0 MB |
| `uniform` | `omlx089_r4_ds_uniform.json` | **14.57** | **1.56×** | 15.4 | 14.0 | 13.2 | 15.7 | 28.8s | 3.87 | 91.8% | 53.1 GB | 14.8 W | 0 MB |
| `uniform_reuse` | `omlx089_r4_ds_uniform_reuse.json` | **17.48** | **1.87×** | 17.3 | 17.9 | 17.5 | 17.2 | **24.8s** | 3.96 | 91.5% | 52.7 GB | 23.6 W | -32 MB |
| `pareto_v4` | `omlx089_r4_ds_pareto_v4.json` | **15.75** | **1.68×** | 14.4 | 17.2 | 14.7 | 16.7 | 26.8s | 3.93 | 91.2% | 56.7 GB | 21.3 W | -8 MB |
| **`zero_shot_online`** | `omlx089_r4_ds_online.json` | **19.70** | **2.11×** | **18.8** | **21.1** | **18.5** | **20.4** | **26.3s** | **4.07** | **92.3%** | **46.1 GB** | **24.6 W** | -16 MB |

- **Paper P1 (`0.8.9` live reproducibility bridge)**: `uniform_reuse` (**17.48 tok/s**, **1.87×** stock) beats `uniform` (**14.57 tok/s**, **1.56×** stock) by **+20.0%** across all 4 measured prompts and reduces `prefix_prime` TTFT by **-13.8%** (`28.8s -> 24.8s`).
- **Peak DS-V4.1**: Calibration-free `zero_shot_online` hits **19.70 tok/s** (**2.11×** stock, **21.1 tok/s** peak, **2.35×** on `coding_warm`), cutting SSD reads **-47.1%** (`87.1 -> 46.1 GB`).

## 2. Jundot-GLM-5.3-Flash-oQ4e-mtp (`r=0.48`, Frozen `a182308207ebd949`)

Clean host runs (0 prefill-evictions, `<= +0.5 MB` swap, 6/6 sane outputs; `r4_glm53_online` hit external 51–105 GB Blender host load and is excluded from the clean table):

| Arm | JSON Artifact | Mean `tok/s` | vs Stock | `coding_warm` | `code_edit` | `topic_zh` | `prefix_suf` | `prime` TTFT | MTP `t/cyc` | Hit % | `cw` SSD | GPU W | Swap Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` (`0.8.9`) | `omlx089_baseline_20270101.json` | **6.17** | 1.00× | 6.8 | 5.7 | 6.4 | 5.8 | 30.8s | 2.51 | 72.2% | 155.4 GB | 7.5 W | +0.3 MB |
| `lossless` | `omlx089_r4_glm53_lossless.json` | **6.70** | **1.09×** | 7.7 | 6.4 | 7.3 | 5.4 | **24.0s** | 2.51 | 75.8% | 155.9 GB | 23.4 W | 0 MB |
| `lucky_pareto` | `omlx089_r4_glm53_pareto.json` | **9.50** | **1.54×** | 10.8 | 9.8 | 8.7 | 8.7 | 29.0s | 2.61 | 82.9% | 99.6 GB | 12.3 W | 0 MB |
| **`lucky_speed`** | `omlx089_r4_glm53_speed.json` | **11.20** | **1.82×** | **13.1** | **11.8** | **10.6** | **9.3** | 27.3s | **2.86** | **84.3%** | **85.7 GB** | 15.2 W | +0.5 MB |

## 3. NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (Mistral-5-Nano)

| Config / Arm | JSON Artifact | Mean `tok/s` | vs Stock | `coding_warm` | `code_edit` | `topic_zh` | `prefix_suf` | `prime` TTFT | MTP `t/cyc` | Hit % | `cw` SSD | GPU W | Swap Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fullram` Stock (`0.8.9`) | `omlx089_baseline_20270101.json` | **69.28** | 1.00× | 62.7 | 61.3 | 68.3 | 84.8 | 5,579 ms | 2.39 | n/a | n/a | 26.9 W | -200 MB |
| **`fullram` Lossless** (idle GPU) | `omlx089_r2_nano95_fullram_lossless.json` | **100.43** | **1.45×** | **79.4** | **110.0** | **104.4** | **107.9** | **2,802 ms** | **2.67** | n/a | n/a | 65.0 W | 0 MB |
| `r=0.48` + MTP Stock (`0.8.9`) | `omlx089_baseline_20270101.json` | **HTTP 409** | blocked | — | — | — | — | — | — | — | — | — | — |
| `r=0.48` + MTP Lossless (idle GPU) | `omlx089_r2_nano95_r48_lossless.json` | **31.70** | unblocked | 26.5 | 28.6 | 34.2 | 37.5 | 5,223 ms | 2.46 | 87.6% | 20.1 GB | 18.2 W | 0 MB |
| `r=0.48` + MTP `zero_shot_online`* | `omlx089_r4_nano95_r48_online.json` | **29.73*** | unblocked | 29.3 | 30.2 | 30.3 | 29.1 | 9,374 ms | 2.50 | **93.4%** | **10.4 GB (-48%)** | 25.3 W | 0 MB |

*\*Note: `r4_nano95_r48_online` ran during an external multi-process Blender job (`51–105 GB RAM`, `600%+ CPU`, starting ~14:07) and is excluded from paper tables alongside `r4_glm53_online`, `r4_nano95_r48_{lossless,pareto}`, and `r4_nano95_fullram_lossless`. Clean pre-Blender runs (`DS-V4.1` all 6 Round-4 arms, `GLM-5.3` `stock`/`lossless`/`pareto`/`speed`, and `NemoChonk-Nano-95B` idle `fullram` + `r=0.48+MTP` lossless) are all independently verified PASS with `<= +0.5 MB` swap, 0 prefill evictions, and 6/6 sane outputs.*

## 4. Deferred Follow-Up
- **Phase 3 P2 (24-question GSM8K `max_tokens=1024` sensitivity check on `DeepSeek-V4.1-Flash-1214`, ~147 GB RAM)**: Deferred because an unrelated host Blender job (`pid 53541`) held 104.8 GB RAM (52% of host) at closeout, leaving insufficient safe headroom for a 147 GB model without swapping. Reproducible driver is staged and dry-run verified (`24` questions: 10 discordant + 14 standard from `artifacts/counterbalanced_plan.json`).

