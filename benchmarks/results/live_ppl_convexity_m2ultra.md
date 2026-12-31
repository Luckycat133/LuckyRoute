# DeepSeek-V4.1 on WikiText-2

GPU teacher forcing with simulated residency. Cold miss rates are fractions of routed assignments under fixed masks. These runs measure no serving throughput.

The resident-margin control demotes absent experts within 0.42 of the resident cutoff. It has no learned reuse-distance predictor.

## Log–log regression
Fit across 10 penalty values (df=8), gamma_hat=0.3556 [95% resampled range 0.2929, 0.4964], a_hat=0.173188, R2_log=0.9355

## Uniform Penalty Sweep
| delta | s (sub_frac) | cold_miss | kl_mean | ppl | delta_ppl_% |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.03607 | 0.07105 | 0.05331 | 3.0554 | +2.01% |
| 0.10 | 0.05153 | 0.05559 | 0.06127 | 3.0319 | +1.22% |
| 0.15 | 0.06074 | 0.04638 | 0.06473 | 3.0537 | +1.95% |
| 0.20 | 0.06658 | 0.04054 | 0.06341 | 3.0369 | +1.39% |
| 0.30 | 0.07500 | 0.03212 | 0.06853 | 3.0383 | +1.44% |
| 0.40 | 0.08080 | 0.02632 | 0.07039 | 3.0498 | +1.82% |
| 0.50 | 0.08483 | 0.02229 | 0.07308 | 3.0647 | +2.32% |
| 0.60 | 0.08746 | 0.01966 | 0.06920 | 3.0215 | +0.87% |
| 0.70 | 0.08977 | 0.01735 | 0.07483 | 3.0320 | +1.23% |
| 0.85 | 0.09258 | 0.01454 | 0.07747 | 3.0511 | +1.86% |

## Evaluation Modes
| mode | ppl | delta_ppl_% | kl_mean | cold_miss |
|---|---:|---:|---:|---:|
| exact | 2.9953 | +0.00% | 0.00000 | 0.10712 |
| Uniform penalty 0.40 | 3.0498 | +1.82% | 0.07039 | 0.02632 |
| Resident margin 0.42 | 3.0393 | +1.47% | 0.06684 | 0.02594 |
| Calibrated LuckyRoute | 3.0329 | +1.26% | 0.05487 | 0.03340 |
| Online calibration | 3.1917 | +6.56% | 0.11040 | 0.03682 |
| Variable expert count | 2.9859 | -0.31% | 0.04862 | 0.08226 |
