# Multi-Model WikiText-2 PPL & Offload Report (multimodel_wikitext2_ppl_verified)

- Resident fraction: `0.48`
- Chunks x tokens: `4 x 512`

| Model | Mode | Tokens | PPL | Mean NLL | KL vs Exact | Top-1 % | Top-5 % | Offload Hit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen4 | exact | 2048 | 7.3026 | 1.988229 | - | - | - | 95.27 |
| qwen4 | calibrated_luckyroute | 2048 | 7.6874 | 2.03958 | 0.111964 | 88.18 | 99.27 | 98.62 |
| qwen4 | zero_shot_online | 2048 | 7.342 | 1.993606 | 0.023278 | 92.63 | 99.85 | 95.31 |
| nano95 | exact | 2048 | 7.9002 | 2.06689 | - | - | - | 93.49 |
| nano95 | calibrated_luckyroute | 2048 | 7.9666 | 2.075263 | 0.011116 | 96.39 | 99.95 | 98.53 |
| nano95 | zero_shot_online | 2048 | 7.9002 | 2.06689 | 0.0 | 100.0 | 100.0 | 93.69 |
| glm53 | exact | 2048 | 3.0185 | 1.104775 | - | - | - | 84.83 |
| glm53 | calibrated_luckyroute | 2048 | 3.3343 | 1.204265 | 0.185242 | 87.11 | 98.78 | 94.97 |
| glm53 | zero_shot_online | 2048 | 3.0185 | 1.104775 | 0.0 | 100.0 | 100.0 | 84.8 |
