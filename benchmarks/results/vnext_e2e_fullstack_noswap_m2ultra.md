# LuckyRoute vNext End-to-End M2 Ultra Benchmark

- **Timestamp (UTC)**: `2026-12-26T16:42:19Z`
- **Port**: `18011`
- **LuckyRoute Commit**: `3894e7f`
- **Stock oMLX Commit**: `dca25f1`
- **Optimized Kernels Commit**: `installed`

## DeepSeek-V4.1-Flash-1214

| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_kernels_only` | 18.82 | - | 17456.4 | 2.92 | 90.05% | 332489.3 |
| `kernels_plus_luckyroute_calibrated` | 38.75 | - | 15906.8 | 2.80 | 93.72% | 201787.4 |
| `kernels_plus_luckyroute_entropy_clique` | 31.93 | - | 16975.5 | 2.87 | 93.22% | 217655.0 |
| `kernels_plus_luckyroute_elastic_k` | 36.30 | - | 15998.2 | 3.17 | 92.80% | 210679.9 |
| `kernels_plus_luckyroute_zero_shot_online` | 33.15 | - | 15654.7 | 3.09 | 93.12% | 218200.1 |
