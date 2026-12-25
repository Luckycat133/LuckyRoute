# Literature Survey & Research Positioning (`moe-hotroute`, Dec 2026)

## 1. Landscape of Offloaded MoE Inference (2024–2026)

| Category | Representative Works | Core Mechanism | Gap vs. Our Setting (475GB MoE + NVMe SSD + MTP Speculative Decode on 192GB UMA) |
|---|---|---|---|
| **Reactive / ML Cache Eviction** | MoE-Infinity (2024), SwapMoE (2024), **FlashMoE** (`arXiv:2601.17063`) | Request traces & ML recency/frequency eviction policies | Eviction alone cannot beat the working-set miss floor (~8–10% in 100k coding agents) or hide 1.5–1.9 GB/cycle NVMe reads. |
| **Lossless Cross-Layer Prefetching** | ProMoE (2024), Fate (2025), **Edge0** (`arXiv:2609.18063`) | Train lightweight per-layer prerouters (`L -> L+1`) to overlap SSD/PCIe reads with compute | Pure lossless prefetch hits an information-theoretic & bandwidth wall: shallow layers evolve rapidly, and when verify cycles trigger ~100 cold misses/cycle, NVMe read time (~190 ms) exceeds the ~60 ms GPU compute window regardless of prediction accuracy. |
| **Cache-Aware Routing & Substitution** | AdapMoE (2024), **Mixture of Cache-Conditional Experts** (`arXiv:2412.00099`), **Cache-Aware Joint Router Adaptation** (`arXiv:2609.04895`), **CECAR** (`arXiv:2611.20119`, NeurIPS 2026) | Bias routing toward resident experts, adapt routers via post-training, or apply margin-bounded reuse-distance-aware routing | Post-training (`2609.04895`) mutates backbone weights (infeasible for 475GB local quantized checkpoints). Binary uniform penalties hurt sensitive layers. None co-design router calibration with multi-horizon prefetching for surviving high-margin misses. |
| **Mixed-Precision / Bitplane Offloading** | HOBBIT (2024), **PagedMoE** (`arXiv:2611.03173`) | Fetch lower-precision cold experts or prefix-compatible bitplanes from SSD | Requires re-quantizing/re-packing 475GB base weights into custom bitplane layouts; orthogonal to zero-weight-mutation routing + prefetch. |
| **Speculative Decoding + MoE Offloading** | **SpecMoEOff** (`arXiv:2508.21706`), **SP-MoE** (`arXiv:2510.10302`), **MoE-SpeQ** (`arXiv:2511.14102`), **MoE-Spec** (`arXiv:2602.16052`) | Overlap H2D transfers with speculative verification, use drafters to prefetch, or cap active expert footprint during verification (`MoE-Spec`) | Primarily target PCIe CPU↔GPU offloading on smaller MoEs, not 384-expert NVMe-offloaded models with unified-memory speculative verify fan-out. |

## 2. Key SOTA Insights to Incorporate in `moe-hotroute`

1. **Co-Design Synergy (Our Core Thesis)**:
   - Cache-aware routing (Head 1) and lookahead prefetching (Head 2) are **super-additive**, not independent:
   - Head 1 cuts low-margin cold misses by 3×–5×, bringing total SSD volume *inside* the ~60 ms GPU compute window so I/O overlap becomes physically achievable.
   - Simultaneously, filtering out noisy low-margin misses leaves only **high-margin specialist misses**, boosting Head 2 `m=1` lookahead F1 from `65.3%` → `72.2%` across 40 layers (and `83%–87%` in deep layers), while Head 2 conditions its lookahead on Head 1's effective bias so zero SSD bandwidth is wasted prefetching experts that Head 1 will reroute!
2. **Layer-Wise Sensitivity Allocation (`delta_L*`) + Dynamic Redundancy (`E_L`)**:
   - Avoids the uniform-threshold trap (identified in CECAR & AdapMoE) via exact per-layer KL-per-saved-miss knapsack allocation and dynamic live-set expert similarity `max_{r in R_L} <u_c, u_r>` — with **0 bytes** of base-weight mutation and `< 8 MB` total sidecar size.
3. **Next-Step Upgrade Inspired by `MoE-Spec` (`2602.16052`) & `CECAR` (`2611.20119`)**:
   - **Batch-Union Speculative Budgeting**: During `nb`-token MTP verification (`nb=5`), once any token in the batch pays the SSD read for cold expert `e`, `e` is *free* for the remaining tokens in the batch; conversely, singleton cold misses on low-confidence tail draft tokens can be budgeted more tightly than token 0.
   - **Reuse-Distance / LFU-Aware Soft Bias**: Weighting cold penalties by LFU recency/reuse score (already tracked in `oMLX` Scratch-LFU) rather than pure binary presence prevents thrashing.
