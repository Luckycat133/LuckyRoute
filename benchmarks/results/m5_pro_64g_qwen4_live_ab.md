# LuckyRoute End-to-End Apple M5 Pro 64 GB Live A/B Benchmark (Qwen4-35B-A3B)

- **Timestamp (UTC)**: `2026-12-27T07:52:55Z`
- **Port**: `18022`
- **LuckyRoute Commit**: `unknown`
- **Stock oMLX Commit**: `unknown`
- **Optimized Kernels Commit**: `installed`

## Qwen4-35B-A3B-oQ4e-mtp

| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_kernels_only` | 41.67 | - | 1767.1 | 2.74 | 88.00% | 49624.8 |
| `kernels_plus_luckyroute_calibrated` | 50.33 | - | 2064.7 | 2.87 | 91.53% | 32358.4 |
| `kernels_plus_luckyroute_zero_shot_online` | 42.02 | - | 2115.6 | 2.70 | 88.17% | 49938.0 |
