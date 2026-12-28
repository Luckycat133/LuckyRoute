# Cross-Device Runtime Policy Controller (RSI Follow-Up Specification)

Status: Design specification for follow-up cross-device work layered on top of LuckyRoute. This controller is separate from the single-host M2 Ultra results in the LuckyRoute paper and targets automated policy transfer across heterogeneous unified-memory and discrete-GPU workstations.

## Design Rule

Never let an LLM rewrite inference kernels or routing code on the serving hot path. Instead, treat embedded Recursive Self-Improvement (RSI) as bounded numerical policy search over a verified parameter space $\Theta_{\text{safe}}$, driving LuckyRoute's existing zero-weight-mutation runtime hooks via atomic configuration swaps.

---

## 1. Three-Layer Stack

### Layer 1 — Startup Hardware Profiler (`<= 5 s` Cold-Start Probe)

On first model load (or hardware change), run a bounded micro-benchmark (`<= 5 s`, `<= 128` tokens) to measure the host's physical roof-line parameters:
- Sustained unified RAM or discrete VRAM bandwidth (`BW_ram`, `BW_vram`),
- NVMe sequential read bandwidth and random read latency on 4–21 MB expert slabs (`BW_ssd`, `L_ssd`),
- Per-layer GPU compute time and kernel dispatch latency (`T_gpu_per_layer`, `T_dispatch`),
- Available wired-memory headroom and sustained thermal power envelope.

The profiler emits a normalized hardware vector $\mathbf{fp} \in \mathbb{R}^d$ and checks analytical operating bounds—for example, whether a 2-bit Warm RAM tier satisfies the KKT break-even inequality $\tau_{\text{deq}} + q_L/\lambda_{\text{lat}} < (1 - b_2/b_4)\tau_{\text{ssd}}$ on the target device.

### Layer 2 — Bounded Policy Controller & Cross-Device Prior Store

Keyed by `(hardware_profile, model_family, workload_regime)`:
- Loads warm-start priors from a local/shared policy store populated by previously validated `(hardware_profile, model_family)` runs.
- Updates the numerical policy vector $\theta \in \Theta_{\text{safe}}$ using **SafeOpt** (pessimistic GP/linear upper confidence bound $\widehat{\mathrm{KL}}(\theta) + \beta_t \hat{\sigma}(\theta) \le \tau_{\text{kl}}$, avoiding unconstrained LinUCB KL violations during exploration) or online primal-dual steps with 1--2\% asynchronous shadow counterfactual probing over:
  - **Memory layout**: per-layer resident slot counts (`Head 0`) and `4-bit Hot / 2-bit Warm / 4-bit Cold SSD` byte split (`TieredPrecisionAllocator`).
  - **Prefetch thresholds**: lookahead horizon (`m = 1, 2`), score cutoffs (`min_score_L1`, `min_score_L2`), per-layer prefetch cap, and co-activation clique eviction weights (`CoActivationCliqueCache`).
  - **Routing & speculation**: depth-tapered cold penalties, entropy gate strength, 3-action Elastic-K thresholds (`lam_ram`, `lam_ssd`, `k_min`), and speculative draft burst width (`AdaptiveBurstController`).
- Emits signed, immutable JSON policy snapshots—zero runtime code generation.

### Layer 3 — LuckyRoute Runtime Actuators (Serving Hot Path)

Existing LuckyRoute primitives (`HotRouteRuntime`, `<10 us/layer` single-threadgroup Metal kernels, `DirectLogitRes`, `OnlineSelfCalibratingLuckyRoute`, `TieredPrecisionAllocator`, `AdaptiveBurstController`, `route_elastic_batch_union_metal`) read $\theta$ through a double-buffered atomic pointer swap **strictly at decode-step boundaries** (never mid-forward across layers, preserving cross-layer `slot_table` consistency) at `< 1%` control-plane overhead.

---

## 2. Safety Bounds & Automatic Rollback

1. **Bounded Parameter Space ($\Theta_{\text{safe}}$)**: Enforces hard invariants on shallow-layer zero/low penalty bounds, Rank-0 and anchor-token protection floors, wired-RAM byte ceiling, and non-negative depth monotonicity. Kernel source and model weights are read-only.
2. **Held-Out Replay Gate ($\ge 2{,}048$ tokens or SPRT)**: Before promoting a candidate snapshot $\theta'$, the controller scores it on a held-out replay window of at least $2{,}048$ tokens (or via a Sequential Probability Ratio Test, avoiding high-variance false negatives observed on 256-token probes) and requires $\mathrm{KL}(P_{\theta'} \| P_{\text{base}}) \le \tau_{\text{kl}}$ and $\Delta\mathrm{PPL} \le \tau_{\text{ppl}}$.
3. **Sliding-Window Watchdog Rollback**: Live telemetry monitors `(tok/s, TTFT, miss_rate, MTP accept_rate, router_entropy)`. If throughput or acceptance drops beyond tolerance across $k$ consecutive windows, the runtime reverts atomically at the next decode-step boundary to the last verified snapshot $\theta^\star$ and marks `(fp, regime_cluster, theta')` infeasible with an exponentially decaying TTL (preventing permanent cross-regime blacklisting).

---

## 3. Two-Person Implementation Split

| Area | LuckyRoute Runtime Track (Apple Silicon / Actuators) | Policy & Cross-Backend Track (Controller / Linux GPU) |
|---|---|---|
| **Runtime & Kernels** | M2 Ultra / M5 Pro Metal kernels, `HotRouteRuntime`, `oMLX` / `mlx-lm` hooks | `CUDA` / `Vulkan` / `llama.cpp` expert-offload actuator hooks |
| **Profiling & Harness** | Zero-steering A/B benchmark suite, replay quality gates, artifact manifests | 5-second startup hardware profiler and cross-device feature normalization |
| **Policy & Priors** | Parameter bounds for `OnlineSelfCalibratingLuckyRoute`, `TieredPrecision`, `Elastic-K` | Contextual bandit / CMA-ES search loop and cross-device policy store |

---

## 4. Two-Week Prototype Schedule

- **Days 1–3 (Schema & Startup Profiler)**: Freeze the JSON policy schema; run the 5-second hardware profiler across M2 Ultra 192 GB, M5 Pro 64 GB, and Linux discrete-GPU offload hosts.
- **Days 4–7 (Replay Gate & Watchdog)**: Wire the held-out KL/PPL gate and sliding-window rollback; inject deliberately bad policy vectors to verify deterministic `< 1%`-overhead recovery.
- **Days 8–11 (Cross-Device Warm-Start Transfer)**: Benchmark policy transfer (`M2 Ultra <-> M5 Pro <-> CUDA/Vulkan`) against static defaults, unguarded search, and per-host hand-tuned configs.
- **Days 12–14 (Multi-Host Ablations & Release)**: Package reproduction scripts, multi-host Pareto plots, and the standalone follow-up technical report.
