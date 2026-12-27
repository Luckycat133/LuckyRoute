| Exp ID | Label | Coding Warm `tok/s` (95% CI) | Topic Switch `tok/s` | 16k Cached `tok/s` (prime s) | 50k Cached `tok/s` (prime s) | 96k Cached `tok/s` (prime s) | Mean Hit % | GPU W | Cost (¥/1M tok, 24/7) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_stock` | Stock oMLX R10 (Lossless Baseline) | 25.7 [18.5,32.9] | 14.5 | 17.7 (147.8s) | 0.0 (0.0s) | 0.0 (0.0s) | 95.49% | 14.4 W | ¥14.63 |
| `E13_lucky_pareto` | LuckyRoute v3 Pareto (Head 0+1+2v2 Full-39L, -54% Shallow KL) | 54.5 [47.5,61.4] | 29.5 | 44.3 (1.0s) | 0.0 (0.0s) | 0.0 (0.0s) | 99.56% | 53.1 W | ¥7.12 |
