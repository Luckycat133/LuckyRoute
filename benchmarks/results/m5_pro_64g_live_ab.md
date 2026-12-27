# LuckyRoute End-to-End Apple M5 Pro 64 GB Live A/B Benchmark

- **Timestamp (UTC)**: `2026-12-27T06:11:47Z`
- **Port**: `18021`
- **LuckyRoute Commit**: `unknown`
- **Stock oMLX Commit**: `unknown`
- **Optimized Kernels Commit**: `installed`

## NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp

| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `lossless_kernels_only` | 20.98 | - | 3136.5 | 2.19 | 86.20% | 115979.0 |
| `kernels_plus_luckyroute_calibrated` | 30.30 | - | 2788.0 | 2.30 | 91.42% | 67949.7 |
| `kernels_plus_luckyroute_zero_shot_online` | 26.68 | - | 2575.7 | 2.21 | 86.00% | 111948.3 |
