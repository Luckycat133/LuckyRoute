# LuckyRoute vNext End-to-End M2 Ultra Benchmark

- **Timestamp (UTC)**: `2026-12-26T04:14:29Z`
- **Port**: `18011`
- **LuckyRoute Commit**: `1612bfe`
- **Stock oMLX Commit**: `dca25f1`
- **Optimized Kernels Commit**: `installed`

## DeepSeek-V4.1-Flash-1214

| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_kernels_only` | 16.98 | - | 17191.1 | 2.89 | 89.20% | 366123.7 |
| `kernels_plus_luckyroute_calibrated` | 39.73 | - | 17577.3 | 2.94 | 92.97% | 212278.0 |
| `kernels_plus_luckyroute_entropy_clique` | 33.62 | - | 16536.0 | 2.82 | 93.03% | 215718.5 |
| `kernels_plus_luckyroute_zero_shot_online` | 18.80 | - | 22045.9 | 2.76 | 90.58% | 300471.9 |
