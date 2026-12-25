# LuckyRoute vNext: Zero-Setup Online Self-Calibrating Routing & Cross-Layer Expert Co-Activation Systems

**Module:** [`luckyroute/online_luckyroute.py`](../luckyroute/online_luckyroute.py)  
**Test Suite:** [`tests/test_online_luckyroute.py`](../tests/test_online_luckyroute.py) (`13/13` CPU-only unit tests passing)  
**Scope:** Eliminates static per-model offline calibration (`generalize_eval.py` + `joint_allocator.py`) and independent per-layer LFU/LRU thrashing via two zero-weight-mutation, CPU/GPU-lightweight online primitives validated across five frontier MoE architectures (**DeepSeek-V4.1-Flash**, **GLM-5.3-Flash**, **Mistral-5-Nano-95B**, **NemoChonk-Nano-95B**, and **Qwen4-35B-A3B**).

---

## 1. Motivation & Positioning vs. Static LuckyRoute and 2025–2026 Prior Art

Static 3-Head LuckyRoute demonstrated that co-designing per-layer RAM capacity allocation (Head 0), depth-tapered cache-aware routing (Head 1), and multi-horizon lookahead prefetching (Head 2) breaks the NVMe SSD bandwidth wall for 100B–475B MoE LLMs on unified-memory workstations. However, static offline calibration introduces **three structural limitations** highlighted both in deployment and in internal reproducibility audits (`docs/REVIEWER2_AUDIT.md`):

1. **Per-Model Offline Calibration Barrier:** Measuring layer-wise KL sensitivity $a_L$, fitting convex surrogates, computing expert similarity embeddings $u_e$, and training per-layer Head 2 predictors currently takes `4–8 minutes` of GPU/streaming calibration per checkpoint and quantization format, and risks trace-specific overfitting when workloads shift.
2. **Static Capacity & Penalty Drift:** Fixed Head 0 capacities $C_L$ and static Head 1 penalties $\delta_L$ cannot adapt when a serving workload transitions across regimes (e.g., short chat $\to$ 100k coding agent $\to$ multilingual prose), nor can static offline tables enforce an online SSD miss-rate budget under shifting working sets.
3. **Independent Per-Layer Cache Thrashing:** Standard per-layer LRU/LFU/dLFU eviction treats layer $L$'s resident set $R_L$ as statistically independent of $R_{L-1}$ and $R_{L+1}$. Yet real MoE forward passes travel along strongly correlated multi-layer **"expert highways"** (mean peak conditional co-activation $P(e_{L+1} \mid e_L) = 0.44\text{--}0.64$, a **$3.6\times\text{--}14.8\times$ lift** over marginal frequency on DeepSeek-V4.1). Independent LFU clings to stale experts from abandoned topics and evicts newly prefetched or active-clique downstream experts.

| System | Offline Calib. | Slot Conservation | Dynamic Capacity | Cross-Layer Clique Cache | Learned Prefetch Weights |
|---|---|---|---|---|---|
| **MoE-CORE (2026)** | Trace-based | Static offline | No | No (per-layer history) | None |
| **CECAR (NeurIPS 2026)** | Margin tuning | Uniform | No | No | None |
| **Edge0 / Fate (2025–2026)** | Prerouter training | Uniform | No | Gate lookahead | Yes (per-layer MLPs) |
| **Static LuckyRoute (3-Head)** | 4–8 min / model | Post-hoc greedy repair | No | Head 2 (`7.5–30 MB`) | Yes (DirectLogitRes) |
| **LuckyRoute vNext (This Work)** | **Zero (0 tokens)** | **Exact $\sum_L C_L = C_{\text{tot}}$ at every step** | **Online Mirror Descent** | **O(1) Sparse Clique Evict + Noisy-OR Prefetch (`~1.5–2.9 MB`)** | **Zero (0 params)** |

```mermaid
flowchart LR
    T["Live Token / Verify Batch (nb=1..5)"] --> ZP["ZeroShotSensitivityProxy<br/>Tier 0: exp(-gamma u_L)<br/>Tier 1: +(H_L / m_L)^alpha_s<br/>Tier 2: +(||h_0|| / ||h_L||)^alpha_h"]
    ZP -->|"a_hat_L(t)"| OMD["OnlineSelfCalibratingLuckyRoute<br/>Envelope-Theorem Mirror Descent<br/>Exact KL Box-Simplex + Hamilton Round"]
    OMD -->|"Exact C_L(t), sum C_L = C_tot"| CCC["CoActivationCliqueCache<br/>Log-LRFU + Active-Clique Support<br/>+ Intra-Step Prefetch Pin"]
    OMD -->|"Scale-Invariant delta_L(t)"| EGR["EntropyGatedLuckyRoute<br/>0.0-ULP at delta=0<br/>Stage-2 Batch-Union Monotonic"]
    CCC -->|"Live Slot Table R_L"| EGR
    EGR -->|"Routed Experts A_L"| TRK["OnlineCoActivationTracker<br/>O(1) Sparse Top-B Per-Activation EMA<br/>Dirichlet-Shrunk Noisy-OR (m=1,2)"]
    TRK -->|"Zero-Param Clique Prefetch L->L+1"| CCC
    TRK -->|"Upstream Clique Support"| CCC
```

---

## 2. Method 1: Zero-Calibration Analytic Sensitivity Proxy & Online Primal-Dual Mirror Descent

### 2.1 Physical Origin of Depth-Sensitivity Decay (Theorem 1)

Consider an $N_{\text{blk}}$-block Pre-LN Transformer containing $N$ MoE layers at decoder block indices $b_0 < \dots < b_{N-1}$ with normalized depth $u_L = b_L / \max(N_{\text{blk}} - 1, 1) \in [0, 1]$. When Head 1 substitutes a cold expert $c \notin R_L$ with a resident expert $r \in R_L$ on token $x_t$, the MoE output shifts by $\Delta y_L(x_t) = w_c(x_t)(f_r(x_t) - f_c(x_t))$.

**Proposition 1 (Pre-LN Residual-Stream Perturbation Scaling).** *Let $h_L$ denote the residual stream entering block $L$ and $J_{L \to N_{\text{blk}}} = \frac{\partial h_{N_{\text{blk}}}}{\partial h_L}$ the downstream Jacobian across the remaining $(1 - u_L) N_{\text{blk}}$ blocks. Under a second-order Fisher/KL expansion of final vocabulary logits $\ell(h_{N_{\text{blk}}})$, the expected per-token KL induced by substituting fraction $s_L$ of routes at layer $L$ satisfies*
$$\mathbb{E}\!\left[D_{\text{KL}}\big(p_{\text{exact}} \,\|\, p_{\text{sub}, L}\big)\right] \;\approx\; \frac{1}{2}\,\underbrace{\mathbb{E}\!\left[\|J_{L \to N_{\text{blk}}}\|_{\text{op}}^2\right]}_{\text{downstream expansion }\propto\, e^{-\gamma_0 u_L}} \cdot \underbrace{\frac{\mathbb{E}[\|\Delta y_L\|^2]}{\mathbb{E}[\|h_L\|^2]}}_{\text{angular dilution }\propto\, \|h_L\|^{-2}} \cdot \underbrace{\psi(H_L, m_L)}_{\text{router susceptibility}} \cdot \phi(s_L),$$
*where $\phi(s) = (s / s_{\text{scale}})^p$ ($p > 1$) captures convex marginal substitution cost as larger penalties flip increasingly high-margin experts.*

This yields our **3-Tier Zero-Calibration Analytic Sensitivity Proxy** (`ZeroShotSensitivityProxy`):
$$\hat{a}_L(t) \;=\; \frac{1}{Z(t)}\, \exp(-\gamma_0 u_L) \cdot \left(\frac{\bar{H}_L(t)}{\max(\bar{m}_L(t) / \operatorname{med}_j \bar{m}_j(t), \, \epsilon_m)}\right)^{\alpha_s} \cdot \left(\frac{\|\overline{h}_0(t)\|}{\max(\|\overline{h}_L(t)\|, \, \epsilon_h)}\right)^{\alpha_h},$$
with universal, architecture-agnostic defaults $\gamma_0 = 3.5$, $\alpha_s = 0.25$, $\alpha_h = 0.25$, normalized so $\frac{1}{N}\sum_{L=0}^{N-1} \hat{a}_L(t) = 1$:
- **Tier 0 (Cold-Start, $t = 0$):** Uses only normalized decoder block depth $u_L$ — zero tokens, zero calibration passes.
- **Tier 1 (Online Router Telemetry, $t > 0$):** Incorporates running normalized router entropy $\bar{H}_L(t) \in [0, 1]$ and median-normalized top-$k$ margin $\bar{m}_L(t) / \operatorname{med}(\bar{m})$ — **provably invariant to arbitrary logit/score rescaling** across `sqrtsoftplus`, `sigmoid`, and `softmax` routers.
- **Tier 2 (Optional Residual-Stream Telemetry):** Incorporates live residual-stream L2 norm dilution $\|\overline{h}_0\| / \|\overline{h}_L\|$ when hidden states are accessible.

### 2.2 Online Primal-Dual Stochastic Mirror Descent (Head 0 + Head 1 Co-Design)

We minimize the streaming Lagrangian over total slot budget $C_{\text{tot}}$ and per-layer capacities $\mathbf{c} \in \mathcal{K} = \{ \mathbf{c} \in \mathbb{R}^N : \sum_L c_L = C_{\text{tot}}, \, c_{\text{lo}} \le c_L \le c_{\text{hi}} \}$:
$$\mathcal{L}_t(\mathbf{c}, \boldsymbol{\delta}; \lambda) \;=\; \sum_{L=0}^{N-1} \Big[\, a_L^{\text{eff}}(t)\, \phi\!\big(s_L(t; c_L, \delta_L)\big) \;+\; \lambda \, m_L(t; c_L, \delta_L) \,\Big], \qquad a_L^{\text{eff}}(t) = a_0 \, \hat{a}_L(t).$$

1. **Exact Envelope-Theorem Slot Gradient (Head 0):** Giving $+1$ RAM slot to layer $L$ promotes the boundary ("frontier") expert of traffic density $p_L^{\text{frontier}}(t)$ into RAM. Let $\rho_L^{\text{miss}}(t) = m_L(t) / \max(m_L^{\text{raw}}(t), \epsilon) \in [0, 1]$ be the realized fraction of cold requests surviving Head 1 to hit SSD. Avoiding one cold request saves $\lambda$ with probability $\rho_L^{\text{miss}}$ (eliminated SSD miss) and saves marginal KL $\min(\lambda, a_L^{\text{eff}} \phi'(s_L))$ with probability $1 - \rho_L^{\text{miss}}$ (eliminated Head 1 substitution):
   $$g_L^{(c)}(t) \;=\; -p_L^{\text{frontier}}(t)\,\Big[\,\rho_L^{\text{miss}}(t)\,\lambda \;+\; \big(1 - \rho_L^{\text{miss}}(t)\big)\,\min\!\big(a_L^{\text{eff}}(t)\,\phi'(s_L(t)),\,\lambda\big)\,\Big].$$
   Notice the self-balancing property: on sensitive shallow layers ($\delta_L \approx 0 \implies \rho_L^{\text{miss}} = 1$), each extra slot captures the full SSD cost $p_L^{\text{frontier}}\lambda$; on insensitive deep layers ($\delta_L$ large $\implies \rho_L^{\text{miss}} \ll 1$ and $a_L^{\text{eff}} \phi'(s_L) \ll \lambda$), slot utility collapses, so Mirror Descent **automatically drains RAM from deep layers into shallow/mid layers** — and ONLY to the extent Head 1 is actually absorbing the deep misses!

2. **Exact Entropic Mirror Descent & Exact Integer Conservation:**
   $$\mathbf{c}(t+1) \;=\; \arg\min_{\mathbf{c} \in \mathcal{K}} \Big\{\, \langle \tilde{\mathbf{g}}^{(c)}(t), \mathbf{c} \rangle + \frac{1}{\eta_t} D_{\text{KL}}(\mathbf{c} \,\|\, \mathbf{c}(t)) \,\Big\} \;=\; \operatorname{clip}\!\big(\nu^* \cdot \mathbf{c}(t) \odot e^{-\eta_t \tilde{\mathbf{g}}^{(c)}(t)}, \, c_{\text{lo}}, \, c_{\text{hi}}\big),$$
   where $\nu^* > 0$ is solved to `< 1e-10` tolerance by bracketed bisection (`project_box_simplex_kl`), followed by **Hamilton largest-remainder rounding** (`hamilton_round_capacities`) at epoch boundaries (`rebalance_interval` hysteresis). Unlike post-hoc greedy repair, this guarantees **exact $\sum_L C_L(t) = C_{\text{tot}}$** and $|C_L(t) - c_L(t)| < 1$ at **every step $t$**.

3. **Scale-Invariant Margin-Normalized KKT Update (Head 1):** Setting $\frac{\partial \mathcal{L}_t}{\partial s_L} = 0$ yields the closed-form optimal substitution rate $s_L^*(t) = s_{\text{scale}}\big(\frac{\lambda \, s_{\text{scale}}}{p \, a_L^{\text{eff}}(t)}\big)^{\frac{1}{p-1}}$ (snapped to exact $0.0$ below $s_{\min}$ so ultra-sensitive shallow layers preserve **0.0-ULP exact routing**). Because router scores vary by $10\times$ across architectures (`sigmoid` vs `softmax`), $\delta_L(t)$ is updated in units of the layer's live running margin $\bar{m}_L(t)$:
   $$\delta_L(t+1) \;=\; \operatorname{clip}\!\Big(\delta_L(t) + \eta_{\delta,t}\,\bar{m}_L(t)\,\big(s_L^*(t) - \bar{s}_L(t)\big),\; 0,\; \kappa_\delta \bar{m}_L(t)\Big),$$
   feeding directly into `EntropyGatedLuckyRoute` (preserving exact 0.0-ULP parity at $\delta_L = 0$ and Stage-2 Batch-Union Free-Ride Monotonicity).

4. **Optional Multiplicative Dual Ascent for Target Miss Budget $M_{\text{budget}}$:** When a target SSD miss rate $M_{\text{budget}}$ is specified, a single scalar dual price adapts online via $\lambda(t+1) = \operatorname{clip}\!\big(\lambda(t)\exp(\eta_{\lambda,t}(M_{\text{obs}}(t) - M_{\text{budget}})), \lambda_{\min}, \lambda_{\max}\big)$.

### 2.3 Finite-Sample Regret & Budget-Violation Bound (Theorem 2)

**Theorem 2 (Online Primal-Dual LuckyRoute Regret & Constraint Guarantee).** *Assume per-step convex losses $f_t(\mathbf{c}) = \min_{\boldsymbol{\delta} \ge 0} \mathcal{L}_t(\mathbf{c}, \boldsymbol{\delta}; \lambda)$ with bounded normalized gradients $\|\tilde{\mathbf{g}}^{(c)}(t)\|_\infty \le G$ on the normalized box-simplex $\tilde{\mathcal{K}} = \mathcal{K} / C_{\text{tot}}$. Running Entropic Mirror Descent with step size $\eta_t = \eta_0 / \sqrt{t}$ initialized at uniform $\mathbf{c}(1) = (C_{\text{tot}}/N)\mathbf{1}$ satisfies, for every fixed comparator $\mathbf{c}^* \in \mathcal{K}$:*
$$\operatorname{Regret}_T(\mathbf{c}^*) \;=\; \sum_{t=1}^{T} \big(f_t(\mathbf{c}(t)) - f_t(\mathbf{c}^*)\big) \;\le\; C_{\text{tot}}\left(\frac{\ln N}{\eta_0} + \eta_0 G^2\right)\sqrt{T} \;=\; \mathcal{O}\!\left(C_{\text{tot}}\sqrt{T \ln N}\right),$$
*so average per-step Pareto suboptimality decays as $\mathcal{O}\!\big(\sqrt{\ln(N) / T}\big)$. Moreover, under Slater's condition ($M_{\text{budget}} > \inf_{\mathbf{c}, \boldsymbol{\delta}} \bar{M}(\mathbf{c}, \boldsymbol{\delta})$), multiplicative Dual Ascent with $\eta_{\lambda,t} = \eta_\lambda / \sqrt{t}$ achieves cumulative miss-budget violation*
$$\frac{1}{T}\sum_{t=1}^{T}\big(M_{\text{obs}}(t) - M_{\text{budget}}\big) \;\le\; \mathcal{O}\!\left(\frac{\ln(\lambda_{\max}/\lambda_{\min})/\eta_\lambda + 1}{\sqrt{T}}\right).$$

*Proof Sketch.* By the standard Bregman three-point identity for $\psi(\mathbf{p}) = \sum_L p_L \ln p_L$ (1-strongly convex w.r.t. $\|\cdot\|_1$ by Pinsker's inequality) and the Pythagorean inequality for KL projection onto the convex set $\tilde{\mathcal{K}}$:
$$\langle \tilde{\mathbf{g}}_t, \mathbf{p}_t - \mathbf{p}^* \rangle \;\le\; \frac{1}{\eta_t}\big(D_{\text{KL}}(\mathbf{p}^* \,\|\, \mathbf{p}_t) - D_{\text{KL}}(\mathbf{p}^* \,\|\, \mathbf{p}_{t+1})\big) + \frac{\eta_t}{2}\|\tilde{\mathbf{g}}_t\|_\infty^2.$$
Summing over $t = 1, \dots, T$, noting $D_{\text{KL}}(\mathbf{p}^* \,\|\, \mathbf{p}_1) \le \ln N$ for uniform $\mathbf{p}_1 = \frac{1}{N}\mathbf{1}$ and $\sum_{t=1}^T t^{-1/2} \le 2\sqrt{T}$, yields the primal bound. Because Hamilton rounding satisfies $\|\mathbf{C}(t) - \mathbf{c}(t)\|_\infty < 1$ with exact $\sum_L C_L(t) = C_{\text{tot}}$, integer discretization adds at most $\mathcal{O}(G)$ per step independent of $C_{\text{tot}}$. Applying the mirror-ascent telescoping bound to the dual variable $\ln \lambda(t) \in [\ln \lambda_{\min}, \ln \lambda_{\max}]$ yields the $\mathcal{O}(1/\sqrt{T})$ budget-violation rate. $\square$

---

## 3. Method 2: O(1) Cross-Layer Co-Activation Clique Cache (`CoActivationCliqueCache`)

### 3.1 Sparse Top-$B$ Per-Activation EMA Tracker (`OnlineCoActivationTracker`)

Instead of maintaining dense $E \times E$ transition matrices or training multi-megabyte neural Head 2 predictors, `OnlineCoActivationTracker` maintains a cache-line-compact **Sparse Top-$B$ Heavy-Hitter Adjacency Table** ($B = 16$, horizons $m \in \{1, 2\}$) per layer:
- **Memory Footprint:** For DeepSeek-V4.1 ($40\text{L} \times 384\text{E} \times B=16$, both $m=1$ and $m=2$), total state is **`2.90 MB`** (`~37 KB/layer` for $m=1$ alone) — **$10\times$ smaller than Head 2 v2 (`29.9 MB`)** with **zero learned parameters**.
- **Time Complexity:** $\mathcal{O}(k \cdot B) = \mathcal{O}(1)$ independent of $E$ per token per layer.
- **Key Algorithmic Insight — Per-Activation EMA (Zero Catastrophic Forgetting):** Decaying transitions by wall-clock idle time $\Delta t$ erases dormant topic highways (e.g., forgetting Python's expert clique during 500 tokens of prose). Instead, `OnlineCoActivationTracker` applies EMA decay $\gamma_{\text{obs}} = 0.96$ **only when source expert $u$ actually fires**, retaining dormant topic cliques indefinitely while adapting in $\sim 25$ activations when $u$'s distribution drifts.
- **Empirical-Bayes Dirichlet-Shrunk Noisy-OR Prefetching:** Given active experts $\mathcal{A}_L$ at layer $L$, the downstream activation probability of cold expert $d \notin R_{L+1}$ is:
  $$\hat{P}_{\text{OR}}(d \mid \mathcal{A}_L) \;=\; 1 - \prod_{u \in \mathcal{A}_L} \left(1 - \frac{N_{u \to d}}{N_u + \kappa}\right), \qquad \kappa = 3.0.$$
  **Proposition 3 (Singleton False-Positive Immunity).** *For any singleton observation ($N_u = N_{u \to d} = 1$), $\hat{P}_{\text{OR}}(d \mid \{u\}) = \frac{1}{1 + \kappa} = 0.25 < \theta_{\text{pf}}$ ($\theta_{\text{pf}} = 0.50$), strictly preventing spurious cold prefetches from one-off transitions while converging smoothly toward true highway probabilities after $\ge 4$ co-activations.*

### 3.2 Log-Compressed Adaptive LRFU + Active-Clique Eviction + Prefetch Pinning

Standard LFU suffers severe post-switch thrashing because stale high-frequency experts from an abandoned topic starve newly active experts; standard LRU suffers scan pollution on stationary workloads. `CoActivationCliqueCache` scores every resident expert $e \in R_L$ at step $t$ by:
$$\operatorname{Score}_L(e, t) \;=\; \underbrace{\ln(1 + \operatorname{crf}_L(e)) \cdot \gamma_{\text{eff}}(L, t)^{\Delta t}}_{\text{switch-adaptive log-LRFU}} \;+\; \lambda_{\text{clique}}(L, t)\,\tilde{s}_L\,\underbrace{\sum_{u \in \mathcal{W}_{L-1}} \hat{w}_{L-1}(u)\,\hat{P}_{L-1 \to L}(e \mid u)}_{\text{upstream active-clique support}} \;+\; \underbrace{\infty \cdot \mathbb{I}[\text{pf\_pin}_L(e) = t]}_{\text{intra-step prefetch pin}}.$$
- **Log-compression $\ln(1 + \operatorname{crf})$** preserves hot universal syntax experts while preventing stale $15\times$-count dead-topic experts from starving new-topic arrivals.
- **Online Topic-Switch Detection:** When layer $L$'s short-window miss EMA exceeds $1.35\times$ its long-window miss EMA, $\gamma_{\text{eff}}$ drops from `0.96` $\to$ `0.86` and $\lambda_{\text{clique}}$ doubles (`2.0x`), accelerating eviction of dead-topic experts while protecting the new topic's upstream-coupled clique.
- **Intra-Step Prefetch Pinning:** Experts prefetched at step $t$ from $L-1 \to L$ are pinned for step $t$, eliminating intra-batch self-eviction.
- **Dynamic Capacity Coupling:** `resize_capacities(ctrl.caps)` immediately enforces new Head 0 slot counts from `OnlineSelfCalibratingLuckyRoute` using the same clique-aware eviction scores.

---

## 4. Real-Artifact & Real-Trace Quantitative Verification (CPU-Only)

All metrics below were freshly computed via CPU-only NumPy on the repository's real measured artifacts (`artifacts/generalization/*.json`, `artifacts/deepseek_v41_profiles_v2.json`, `artifacts/bundles/*/profiles.json`) and real DeepSeek-V4.1 router traces (`val_prefill` 2,048 tokens & `train` 10,240 tokens across 40 layers), with **paired 95% bootstrap confidence intervals** (`n_boot = 1000`).

### 4.1 Zero-Calibration Analytic Sensitivity Proxy Across All 5 MoE Architectures

| Model Family | MoE Layers / Blocks | Router Space | Measured Decay (Max/Min) | Tier-0 Spearman $\rho$ (95% CI) | Pearson $r$ | Log-Pearson $r_{\log}$ |
|---|---:|---|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash** | `40 / 40` (`384E`, top-6) | `sqrtsoftplus` (score) | `237.7×` | **`0.9788`** `[0.928, 0.990]` | `0.8999` | `0.9608` |
| **GLM-5.3-Flash** | `42 / 45` (`288E`, top-8) | `sigmoid` (score) | `42.4×` | **`0.9622`** `[0.916, 0.978]` | `0.9179` | `0.9552` |
| **Mistral-5-Nano-95B** | `28 / 40` (`512E`, top-10) | `sigmoid` (score) | `45.0×` | **`0.9677`** `[0.903, 0.986]` | `0.9100` | `0.9667` |
| **Qwen4-35B-A3B** | `40 / 40` (`256E`, top-8) | `softmax` (logit) | `35.2×` | **`0.9184`** `[0.828, 0.958]` | `0.7972` | `0.8808` |
| **NemoChonk-Nano-95B** | `28 / 40` (`512E`, top-10) | `sigmoid` (score) | `31.4×` | **`0.9053`** `[0.762, 0.963]` | `0.8466` | `0.8889` |
| **5-Model Mean (Zero Calib.)** | — | 3 router families | `31×–238×` | **`0.9465`** | **`0.8743`** | **`0.9305`** |

**DeepSeek-V4.1 Physical Signal Ablation (Real Activations & Router Scores, 40 Layers):**

| Zero-Shot / Online Proxy Variant | Uses Depth $u_L$? | Spearman $\rho$ (95% CI) | Pearson $r$ | Log-Pearson $r_{\log}$ | Detects `L01 > L00` Peak? |
|---|---:|---:|---:|---:|---:|
| **Tier 0:** Depth Law $\exp(-3.5 u_L)$ | Yes | `0.9788` `[0.928, 0.990]` | `0.8999` | `0.9608` | No |
| **Tier 1:** Depth + Online Router Suscept. $(H_L / m_L)^{0.25}$ | Yes | **`0.9805`** `[0.939, 0.990]` | `0.8979` | `0.9589` | **Yes** |
| **Tier 2:** Depth + Router + Residual Dilution $(\|h_0\|/\|h_L\|)^{0.25}$ | Yes | `0.9798` `[0.938, 0.990]` | `0.8958` | `0.9523` | **Yes** |
| *Non-Depth Only:* Online Router Suscept. $H_L / m_L$ | **No** | **`0.9167`** `[0.844, 0.951]` | `0.8592` | `0.9098` | **Yes** |
| *Non-Depth Only:* Residual Norm Dilution $\|h_0\| / \|h_L\|$ | **No** | **`0.8984`** `[0.778, 0.961]` | `0.8810` | `0.8365` | No |

> **Key Physical Takeaway:** Even when completely **blind to layer index $L$**, online router susceptibility $H_L / m_L$ ($\rho = 0.9167$) and residual-stream norm dilution $\|h_0\|/\|h_L\|$ ($\rho = 0.8984$, as $\|h_L\|$ grows $4.7\times$ from `8.54` at L00 to `40.84` at L35) independently explain the $238\times$ sensitivity decay — and Tier 1 online router telemetry automatically resolves the non-monotonic `L01 > L00` sensitivity bottleneck (`0.0761` vs `0.0362` KL).

### 4.2 Zero-Calibration Online Primal-Dual Pareto Frontier (Real 40-Layer DeepSeek-V4.1)

Evaluated on `val_prefill` (`2,048` tokens = `64` blocks $\times$ `32` tokens, exact fixed RAM budget $\sum_L C_L = 7,360$ slots = `47.9%` residency, `cap_lo=96, cap_hi=320`). `OnlineSelfCalibratingLuckyRoute` starts completely cold (uniform `184` slots/layer, `delta=0.0`) with **zero access to measured `kl_d035`**, evaluated against the exact convex ground-truth KL model (`kl_power=1.65`) calibrated to measured `deepseek_v41_profiles_v2.json`.

| Method / Operating Point | Cold Miss Rate (95% CI) | Ground-Truth KL (95% CI) | Shallow Cap (`L00–11`) | Deep Cap (`L28–39`) | Shallow $\delta$ | Deep $\delta$ | Exact $\sum C_L$ | KL Reduction vs. Equal-Miss Uniform |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-Cap + Exact (`d=0.00`) | `0.0499` `[0.046, 0.054]` | `0.0000` | `184.0` | `184.0` | `0.000` | `0.000` | `7,360` | Baseline |
| Uniform-Cap + `d=0.02` | `0.0355` `[0.032, 0.040]` | `0.2034` `[0.184, 0.225]` | `184.0` | `184.0` | `0.020` | `0.020` | `7,360` | — |
| Uniform-Cap + `d=0.05` | `0.0252` `[0.022, 0.029]` | `0.4429` `[0.400, 0.491]` | `184.0` | `184.0` | `0.050` | `0.050` | `7,360` | — |
| Uniform-Cap + `d=0.10` | `0.0172` `[0.015, 0.020]` | `0.6606` `[0.593, 0.739]` | `184.0` | `184.0` | `0.100` | `0.100` | `7,360` | — |
| Uniform-Cap + `d=0.20` | `0.0103` `[0.008, 0.013]` | `0.8487` `[0.754, 0.954]` | `184.0` | `184.0` | `0.200` | `0.200` | `7,360` | — |
| Uniform-Cap + `d=0.40` | `0.0059` `[0.005, 0.007]` | `0.9665` `[0.857, 1.093]` | `184.0` | `184.0` | `0.400` | `0.400` | `7,360` | — |
| **Online LuckyRoute (`lam=0.05`)** | **`0.0285`** `[0.026, 0.032]` | **`0.0810`** `[0.070, 0.094]` | `210.1` | `168.3` | **`0.000`** | `0.889` | **`7,360`** | **`-77.9%` (`4.5×` lower KL)** |
| **Online LuckyRoute (`lam=0.15`)** | **`0.0138`** `[0.012, 0.015]` | **`0.3790`** `[0.324, 0.442]` | `227.5` | `142.6` | `0.005` | `1.527` | **`7,360`** | **`-49.7%` (`2.0×` lower KL)** |
| **Online LuckyRoute (`lam=0.35`)** | **`0.0060`** `[0.005, 0.007]` | **`0.6969`** `[0.599, 0.813]` | `245.4` | `133.8` | `0.027` | `1.527` | **`7,360`** | **`-27.9%` (`1.39×` lower KL)** |
| **Online LuckyRoute (`lam=0.80`)** | **`0.0027`** `[0.002, 0.003]` | **`0.8839`** `[0.760, 1.023]` | `252.4` | `135.3` | `0.190` | `1.527` | **`7,360`** | **Dominates `d=0.40` (`2.15×` fewer misses & `-8.5%` KL)** |

Across the offline-calibrated multi-model bundles (`artifacts/bundles/*/profiles.json`), our zero-shot sensitivity proxy $\hat{a}_L$ aligns strongly with offline Head 0 capacities on **NemoChonk-Nano-95B** ($\rho = 0.8584$) and **GLM-5.3-Flash** ($\rho = 0.6392$), while on **Qwen4-35B-A3B** ($\rho = 0.3923$) offline capacities also reflect strong per-layer frontier-density heterogeneity — confirming why our online Envelope-Theorem gradient multiplies sensitivity by live per-layer frontier density $p_L^{\text{frontier}}(t)$ rather than allocating slots from depth alone.

### 4.3 `CoActivationCliqueCache` on Real DeepSeek-V4.1 & Planted Multi-Regime Traces

Evaluated at `cap = 144 / 384` (`37.5%` tight residency) across 12 consecutive real DeepSeek-V4.1 layers on **(A) Multi-Topic Switch** (`2,048` tokens interleaving the 6 most distinct real 256-token document segments from `train`: `A→B→C→D→A→B→E→F`) and **(B) Stationary `val_prefill`** (`1,024` sequential tokens), plus **(C) Planted 4-Regime Markov Cliques** (`8L × 128E`, `cap=40`). Tracker memory is `819 KB` (12L, $m=1,2$, `B=16`, zero learned parameters).

| Benchmark / Cache Policy | Demand Miss Rate | Post-Switch Miss (first 32 tok) | 16-Tok Prefetch Window Prec. | Paired $\Delta$ vs. LRU (95% CI) | Paired $\Delta$ vs. LFU (95% CI) |
|---|---:|---:|---:|---:|---:|
| **(A) Real DeepSeek Multi-Topic Switch (`2,048` tok)** | | | | | |
| Stock `LFU` | `0.1307` | `0.1652` | — | — | — |
| Stock `LRU` | `0.0998` | `0.1669` | — | — | — |
| `CliqueEvict` (`pf=0`, eviction only) | **`0.0975`** | `0.1598` | — | `-0.0023` `[-0.0032, -0.0014]` | `-0.0332` `[-0.0415, -0.0244]` |
| **`CliqueCache` (`pf=2`, $\theta=0.50$)** | **`0.0944`** (`-27.7%` vs LFU) | **`0.1497`** (`-10.3%` vs LRU) | `30.0%` | **`-0.0054`** `[-0.0074, -0.0035]` | **`-0.0362`** `[-0.0445, -0.0278]` |
| **`CliqueCache` (`pf=3`, $\theta=0.42$)** | **`0.0930`** (`-28.8%` vs LFU) | **`0.1458`** (`-12.6%` vs LRU) | `24.6%` | **`-0.0067`** `[-0.0093, -0.0044]` | **`-0.0376`** `[-0.0459, -0.0292]` |
| **(B) Real DeepSeek `val_prefill` (`1,024` tok)** | | | | | |
| Stock `LFU` | `0.0957` | `0.1085` | — | — | — |
| Stock `LRU` | `0.0925` | `0.0979` | — | — | — |
| `CliqueEvict` (`pf=0`, eviction only) | **`0.0910`** | `0.0959` | — | `-0.0015` `[-0.0021, -0.0008]` | `-0.0047` `[-0.0088, -0.0012]` |
| **`CliqueCache` (`pf=2`, $\theta=0.50$)** | **`0.0900`** | `0.0948` | `26.6%` | **`-0.0025`** `[-0.0034, -0.0015]` | **`-0.0057`** `[-0.0099, -0.0022]` |
| **`CliqueCache` (`pf=3`, $\theta=0.42$)** | **`0.0895`** (`-6.5%` vs LFU) | `0.0933` | `21.6%` | **`-0.0030`** `[-0.0041, -0.0018]` | **`-0.0062`** `[-0.0106, -0.0025]` |
| **(C) Planted Multi-Regime Markov Cliques** | | | | | |
| Stock `LFU` / `LRU` | `0.4135` / `0.0732` | `0.6068` / `0.2826` | — | — | — |
| **`CliqueCache` (`pf=2`, $\theta=0.45$)** | **`0.0719`** (`-82.6%` vs LFU) | **`0.2505`** (`-11.3%` vs LRU) | **`57.1%`** (`51.2%` imm.) | `-0.0013` | `-0.3416` |

> Every paired 95% bootstrap CI on real DeepSeek-V4.1 traces (both Multi-Topic Switch and stationary `val_prefill`, both eviction-only and prefetch-enabled) lies **strictly below zero**, confirming statistically significant demand-miss and post-switch stall reductions over **both** LRU and LFU simultaneously.

### 4.4 Zero-Parameter Hybrid Prefetching (`x_L @ W_{L+1}^T` + Online Markov Noisy-OR)

Testing whether zero-parameter Online Markov Co-Activation complements zero-shot gate lookahead (`x_L @ W_{L+1}^T`) on real DeepSeek-V4.1 cold misses (`val_prefill`, `1,024` tokens, `hot_mask_048`):

| Layer Transition | Zero-Shot Gate (`Rec@6`) | Online Markov Alone (`Rec@6`, zero matmul) | Zero-Param Hybrid (`0.65 ZS + 0.35 Markov`) | Architectural Finding |
|---|---:|---:|---:|---|
| **`L00 -> L01`** *(hardest shallow)* | `0.4133` | `0.4020` | **`0.5042` (`+9.09 pp` / `+22.0%`)** | **Large synergy where residual stream drifts fastest** |
| `L05 -> L06` *(mid-shallow)* | `0.6868` | `0.3770` | `0.6454` | ZS-Gate already strong; reduce Markov weight |
| `L14 -> L15` *(transition)* | `0.3456` | `0.3283` | `0.3287` | Comparable; requires nonlinear Head 2 residual |
| `L25 -> L26` *(deep)* | **`0.9103`** | `0.4046` | `0.4051` | Residual stream stationary $\to$ use pure ZS-Gate |
| `L35 -> L36` *(deep)* | **`0.8688`** | `0.4314` | `0.7361` | Residual stream stationary $\to$ use pure ZS-Gate |

**Honest Deployment Rule:** Online Markov Co-Activation provides a **`+9.09 pp` zero-training boost** on the hardest shallow transition (`L00 -> L01`) and achieves `33%–43%` Cold `Rec@6` across *all* depths with **zero hidden-state matmuls** (critical when router activations are unavailable or compute-bound). When hidden states $x_L$ *are* exposed, hybrid fusion should be **depth-gated** (`markov_weight > 0` strictly on rapid-drift shallow layers $u_L < 0.25$, pure `x_L @ W_{L+1}^T` on deep layers $u_L \ge 0.40$) rather than applied uniformly across depth.

---

## 5. Honest Limitations & Next-Step Hardware Integration

1. **Offline Surrogate vs. End-to-End Full-Vocab KL:** Section 4.2 evaluates online capacity/penalty trajectories using the repository's calibrated convex KL model anchored at real measured per-layer `measured_kl_d035` values (CPU-only, zero GPU). End-to-end live `omlx serve` perplexity and `tok/s` verification with live slot reallocation remains the next GPU-side experiment.
2. **Epoch Hysteresis on Physical UMA Slot Buffers:** Rebalancing RAM slots between layers in a live MLX/Metal engine requires freeing cold buffers on shrunk layers before admitting new hot buffers on grown layers; setting `rebalance_interval >= 16`–`64` verify cycles with `min_slot_transfer >= 4` bounds transfer overhead to `< 0.5%` of compute while preserving $\mathcal{O}(\sqrt{T \ln N})$ regret.
3. **Cold-Start Compulsory Miss Floor:** On an unseen domain segment (e.g., first encounter of a brand-new language), `OnlineCoActivationTracker` cannot predict unseen transitions until $\ge 4$ observations accumulate (enforced by Dirichlet shrinkage $\kappa = 3.0$); gains appear immediately upon recurring sub-highways and topic revisits.
