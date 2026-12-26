# LuckyRoute vNext End-to-End M2 Ultra Benchmark

- **Timestamp (UTC)**: `2026-12-26T12:22:24Z`
- **Port**: `18011`
- **LuckyRoute Commit**: `6ebb9e0`
- **Stock oMLX Commit**: `dca25f1`
- **Optimized Kernels Commit**: `installed`

## DeepSeek-V4.1-Flash-1214

| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_kernels_only` | 19.35 | - | 16879.3 | 2.90 | 90.30% | 326680.0 |
| `kernels_plus_luckyroute_calibrated` | 37.10 | - | 22311.0 | 2.67 | 93.65% | 204626.2 |
| `kernels_plus_luckyroute_entropy_clique` | 16.48 | - | 45943.8 | 2.88 | 92.78% | 226923.7 |
| `kernels_plus_luckyroute_elastic_k` | 15.57 | - | 42982.8 | 3.31 | 92.38% | 216583.5 |
| `kernels_plus_luckyroute_zero_shot_online` | 12.78 | - | 36244.6 | 2.62 | 92.85% | 231435.9 |
