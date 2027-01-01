# Stock `oMLX 0.8.9` Phase 1 Baseline (Apple M2 Ultra, 192 GB RAM)

- **Date**: 2027-01-01
- **Hardware**: `Mac14,14` (Apple M2 Ultra, 192 GB unified memory, 76 GPU cores, `iogpu.wired_limit_mb=0`)
- **Engine**: Stock Homebrew `oMLX 0.8.9` (unpatched Cellar, `OMLX_STEER_PROFILES` unset, zero steering, `temperature=0.0`, `seed=42`)
- **Wrapper**: `scripts/quiet_gpu_runner.sh` (Darkbloom cleanly paused & restored: `Daemon: running`, 0 orphan `omlx` servers)
- **JSON Artifact**: `benchmarks/results/omlx089_baseline_20270101.json`
- **Server Logs**: `benchmarks/results/logs_omlx089_stock_089/`

## Summary Table

| Config | Model | Offload / `r` | Coding Warm (`tok/s`) | Code Edit (`tok/s`) | Topic Switch ZH (`tok/s`) | Prefix Suffix (`tok/s`) | Mean (`tok/s`) | Prefix Prime / Suffix TTFT (`ms`) | Mean MTP (`t/cyc`) | Mean MoE Hit % | Mean GPU W | Swap Delta (MB) | Output Sanity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ds_v41_r48` | `DeepSeek-V4.1-Flash-1214` | `True` / `0.48` (+Engram SSD) | 8.70 | 8.50 | 9.20 | 9.50 | **8.97** | 42,666 / 42,849 | 3.13 | 83.62% | 10.5 W | -8.0 | 6/6 OK |
| `glm53_r48` | `Jundot-GLM-5.3-Flash-oQ4e-mtp` | `True` / `0.48` | 6.80 | 5.70 | 6.40 | 5.80 | **6.17** | 30,779 / 38,745 | 2.51 | 72.22% | 7.5 W | +0.32 | 6/6 OK |
| `nano95_r48` | `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `True` / `0.48` + MTP | — | — | — | — | **HTTP 409** | — | — | — | — | — | Rejected by `0.8.9` (`model_settings.py:133`) |
| `nano95_fullram` | `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `False` / `1.0` | 62.70 | 61.30 | 68.30 | 84.80 | **69.28** | 5,579 / 1,109 (`cached=2048`) | 2.39 | n/a | 26.9 W | -200.19 | 6/6 OK |

## Bottleneck Diagnosis (from `logs_omlx089_stock_089/*.server.log`)

1. **`DeepSeek-V4.1-Flash-1214` (`r=0.48`)**:
   - Severe SSD starvation: `coding_warm` fetches **88.3 GB** (4,694 misses, 86.1% hit), `code_edit_burst` fetches **141.7 GB** (7,536 misses, 84.4% hit); GPU sits at only **6.7–8.0 W** during decode (`backbone=17.7–22.7s`, `mtp=160–212ms`).
   - Prefix cache broken: `prefix_prime` (`42.7s`) -> `prefix_suffix` (`42.8s`, `cached=None`, 0% hit), confirming the `base.py:331` double-BOS regression.
2. **`Jundot-GLM-5.3-Flash-oQ4e-mtp` (`r=0.48`)**:
   - Extreme SSD thrashing under plain LRU `SlotCache`: `coding_warm` fetches **155.4 GB** (80.6% hit), `code_edit_burst` fetches **312.1 GB** (67.1% hit, 22,048 misses) -> GPU starved at **4.7–5.0 W** (`backbone=23.0–34.3s`).
   - Prefix cache also missed (`prefix_prime=30.8s`, `prefix_suffix=38.7s`, `cached=None`).
3. **`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`**:
   - Stock `oMLX 0.8.9` `model_settings.py:45-51` (`MOE_OFFLOAD_MTP_MODEL_TYPES`) omits `mistral_large5`, causing `validate_moe_expert_offload` (`:133`) to reject `offload=True + mtp=True` with HTTP 409.
   - At full RAM (`offload=False`), decode reaches **69.28 tok/s** mean (peak **84.80 tok/s** on `prefix_suffix` with `cached=2048` reducing TTFT 5.0x from `5,579 ms` to `1,109 ms`).
