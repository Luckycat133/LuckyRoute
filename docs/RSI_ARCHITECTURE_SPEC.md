# LuckyRoute v2: Cross-Device Safe Recursive Self-Improvement (RSI) Deployment Controller

> Architecture & Collaboration Specification (MLSys / ASPLOS / OSDI Systems Blueprint)

## Core Design Principle
Never let an LLM rewrite inference kernels or routing code on the hot path. Instead, formulate embedded **Recursive Self-Improvement (RSI)** as **closed-loop policy search over a bounded, formally verified parameter manifold** $\Theta_{\text{safe}}$ layered directly on top of LuckyRoute's existing zero-base-weight-mutation actuators.

---

## 1. Three-Layer Architecture

### Layer 1 — 5-Second Hardware Roofline Profiler (Cold-Start Fingerprint)
At engine startup (or on first model load), execute a bounded micro-benchmark ($\le 5\text{ s}$, $\le 128$ tokens) measuring real device characteristics:
- Unified RAM / VRAM sustained bandwidth (`BW_ram`, `BW_vram`),
- NVMe SSD sequential & 4–18 MB expert-slab random read bandwidth and latency (`BW_ssd`, `L_ssd`),
- GPU compute throughput & kernel dispatch latency (`T_gpu_per_layer`, `T_dispatch`),
- Available residency memory headroom and thermal throttle slope.

Outputs a normalized device fingerprint $\mathbf{fp} \in \mathbb{R}^d$ and feasible operating envelope (e.g., whether 2-bit Warm RAM satisfies the KKT break-even law on this hardware).

### Layer 2 — Safe Bandit / Evolutionary Policy Brain (Embedded RSI Core)
Indexed by `(device_fingerprint, model_family, workload_regime)`:
- Queries a persistent **Cross-Device Policy Memory Store** for warm-start priors from similar hardware/model fingerprints.
- Runs low-overhead **Contextual LinUCB / CMA-ES / Online Primal-Dual** search strictly inside $\Theta_{\text{safe}}$, optimizing the joint deployment & prefetch policy vector $\theta$:
  - **Deployment allocation**: per-layer RAM capacity (`Head 0`), `4-bit Hot / 2-bit Warm / 4-bit SSD` tier split (`TieredPrecisionAllocator`).
  - **Prefetch orchestration**: lookahead depth (`m = 1, 2`), confidence score thresholds (`min_score_L1`, `min_score_L2`), max experts prefetched per layer, co-activation clique eviction weight (`OnlineCoActivationTracker`).
  - **Routing & speculation**: depth-tapered cold penalties, entropy gate strength, 3-action Elastic-K thresholds (`lam_ram`, `lam_ssd`, `k_min`), and adaptive speculative burst width (`AdaptiveBurstController`).
- Emits signed, immutable policy snapshots — zero runtime code generation.

### Layer 3 — Existing LuckyRoute Actuators (Production Hot Path)
Existing verified LuckyRoute primitives (`HotRouteRuntime`, `<10 us` fused single-threadgroup Metal kernels, `DirectLogitRes`, `OnlineSelfCalibratingLuckyRoute`, `TieredPrecisionAllocator`, `AdaptiveBurstController`, `route_elastic_batch_union_metal`) consume $\theta$ via double-buffered atomic swap with **$< 1\%$ control-plane overhead**.

---

## 2. Safety Invariants & Zero-Regression Rollback Guardrails

1. **Closed, Bounded Policy Manifold ($\Theta_{\text{safe}}$)**: Hard bounds on shallow-layer protection, Rank-0 protection, RAM ceiling, and non-negative penalty monotonicity; arbitrary kernel/AST mutations are disallowed.
2. **Shadow Quality Gate**: Candidate policies $\theta'$ are checked against a lightweight calibration replay window before promotion; promotion requires $\mathrm{KL}(P_{\theta'} \| P_{\mathrm{base}}) \le \tau_{\mathrm{kl}}$ and $\Delta\mathrm{PPL} \le \tau_{\mathrm{ppl}}$.
3. **Zero-Regression Watchdog Rollback**: Continuous sliding-window telemetry tracks `(tok/s, TTFT, miss_rate, MTP accept_rate, entropy drift)`. Any degradation across $k$ consecutive windows triggers immediate atomic rollback to the last verified $\theta^*$ and blacklists the failing `(fp, theta')` region.

---

## 3. Clean 2-Person Collaboration Split

| Track | LuckyRoute Core Side (Apple Silicon / Actuators) | Collaborator Side (Embedded RSI Brain / Cross-Backend) |
|---|---|---|
| **Execution & Kernels** | M2 Ultra / M5 Pro Metal actuators, `HotRouteRuntime`, `oMLX` / `mlx-lm` / `llama.cpp` hooks | Non-Apple backend abstraction (`CUDA` / `Vulkan` / `llama.cpp` offload hooks) |
| **Profiling & Harness** | Standardized A/B benchmark harness, quality gates, reproducibility ledger (`artifacts/`) | 5-second Hardware Roofline Profiler & cross-device fingerprint normalization |
| **RSI Policy & Memory** | Safety guardrails & `OnlineSelfCalibratingLuckyRoute` / `TieredPrecision` / `Elastic-K` contracts | Contextual Bandit / Evolutionary RSI search + Cross-Device Policy Memory Store |

---

## 4. Two-Week MVP Roadmap (Joint Paper & Open-Source v2)

- **Days 1–3 (Schema & Profiler)**: Freeze `PolicySchema v2` JSON contract; run the 5-second Roofline Profiler on M2 Ultra 192 GB, M5 Pro 64 GB, and collaborator's GPU/workstation nodes.
- **Days 4–7 (Shadow Gate & Watchdog Rollback)**: Wire KL/PPL shadow check + automatic rollback; verify 100% zero-regression recovery under injected bad policies at $<1\%$ overhead.
- **Days 8–11 (Cross-Device Transfer)**: Evaluate Policy Memory Store warm-start transfer (`M2 Ultra <-> M5 Pro <-> CUDA/Vulkan`) against (a) zero-shot static config, (b) unguarded RSI, and (c) hand-tuned oracle.
- **Days 12–14 (Ablations & Release)**: Generate multi-device Pareto frontiers, reproducibility scripts, and v2 RFC / joint systems paper draft.
