"""Multi-Tenant Expert-Affinity Request Co-Scheduling & Shared-Slot Continuous Batching.

Extends LuckyRoute from single-request (B = 1) offloading to concurrent multi-tenant
and agent-swarm serving (B = 2..16 active decode micro-batches drawn from Q concurrent
sessions spanning heterogeneous domains such as coding, math, Chinese prose, and
SQL/JSON).

Core Algorithmic Components
---------------------------
1. ``RequestExpertProfile`` (O(1) Online Per-Request Expert Fingerprint):
   Maintains a lightweight, zero-GPU-sync per-request expert working-set signature
   updated directly from routed expert IDs on the host:
     - Exponentially-decayed sparse Top-M expert activation weights per tracked layer
       using lazy timestamp scaling (O(k) per layer, < 8 KB/request).
     - Bit-packed uint64 active working-set bitmasks (ceil(E / 64) words/layer) for
       fast bitwise overlap and popcount evaluation.
     - Optional 64-bit SplitMix64 MinHash signature for O(1) Jaccard estimation.

2. ``AffinityBatchScheduler`` (Submodular Marginal-SSD-Cost Co-Scheduler):
   Given Q active/waiting decode requests and micro-batch budget B_max, selects
   micro-batch S maximizing

       J(S) = sum_{r in S} w_r(age_r) - lambda_io * Phi(S; R),

   where

       Phi(S; R) = sum_L omega_L * sum_{e not in R_L} (1 - prod_{r in S} (1 - p_{r,L}(e)))

   is the exact expected unique cold-expert union outside the live resident set R.
   Because Phi(S; R) is normalized, monotone non-decreasing, and submodular, it
   exhibits diminishing marginal SSD cost (Delta_Phi(r | T) <= Delta_Phi(r | S) for
   S subseteq T), rewarding domain-aligned co-scheduling and live cache warmth.
   With starvation-free aging w_r(age) = w_{0,r} + alpha_age * age^beta (beta >= 1),
   every active request is deterministically guaranteed to be scheduled within

       W_max <= floor(((lambda_io * Delta_max + delta_w0) / alpha_age)^(1 / beta))
                + 1 + floor((Q - 1) / B_max)

   steps, bounding worst-case and P99 inter-token latency (ITL).
   Also provides ``solve_submodular_slab_coverage`` for the dual monotone submodular
   shared working-set selection problem with exact (1 - 1/e) Nemhauser-Wolsey-Fisher
   approximation guarantee.

3. ``MultiTenantBatchUnionRouter`` (Cross-Tenant Shared-Slot LuckyRoute):
   Composes cleanly with ``AffinityBatchScheduler`` in two operating modes:
     - **Lossless 0.0-ULP Mode** (``lossless=True`` or ``delta_L == 0``):
       Zero logit perturbation (bit-identical top-k and weights, max_abs_diff == 0.0).
     - **Multi-Tenant Shared-Slot LuckyRoute**:
       Extends entropy-gated Stage-2 Batch-Union Free-Ride across *different*
       concurrent requests in the same micro-batch (supporting both score+bias
       routers such as DeepSeek-V4.1, GLM-5.3-Flash, Mistral-5 and logit-space
       softmax routers such as Qwen4-35B), with per-request penalty scaling enabling
       Mixed-SLA 0.0-ULP VIP isolation (lossless VIP tenants get bit-identical
       routing while donating their cold expert fetches as free-rides to peers)
       and strict Stage-2 zero-extra-SSD-read monotonicity.

4. ``MultiTenantSlotGuard`` (Working-Set-Aware Admission & Eviction Guard):
   Prevents mutual SlotCache eviction thrashing across concurrent tenants by
   combining dual-timescale LRFU with submodular concave multi-tenant coverage
   utility, active-tenant intersection-core protection, intra-step micro-batch
   pinning, and admission hysteresis.

All core routines are pure CPU Python/NumPy (zero GPU / MLX dependency) and fully
deterministic.
"""

from luckyroute._batch_helpers import (
    REPO_ROOT,
    AffinitySchedulerConfig, BatchSelectionResult, ExpertProfileConfig,
    FamilyTraceSpec, MultiDomainWorkload, MultiTenantMethodMetrics,
    MultiTenantRouteOutput, MultiTenantRouterConfig, PendingRequest,
    RequestExpertProfile, SlotAccessStats, SlotGuardConfig,
    SubmodularSlabResult, _POPCOUNT_LUT, _SPLITMIX_C1, _SPLITMIX_M1,
    _SPLITMIX_M2, _UINT64_MAX, _splitmix64_hash_matrix, bitset_popcount,
    bool_mask_to_bitset,
)
from luckyroute._batch_affinity import AffinityBatchScheduler
from luckyroute._batch_union_router import (
    MultiTenantBatchUnionRouter, MultiTenantSlotGuard, StockLFUSlotCache,
)
from luckyroute._batch_eval import (
    _paired_bootstrap_ratio_ci, _paired_bootstrap_rel_reduction_ci,
    _step_latency_ms, evaluate_five_family_multi_tenant_suite,
    evaluate_real_deepseek_multi_session_trace,
    generate_calibrated_multi_domain_workload,
    load_five_family_trace_specs, simulate_multi_tenant_workload,
)

__all__ = [
    "AffinityBatchScheduler",
    "AffinitySchedulerConfig",
    "BatchSelectionResult",
    "ExpertProfileConfig",
    "FamilyTraceSpec",
    "MultiDomainWorkload",
    "MultiTenantBatchUnionRouter",
    "MultiTenantMethodMetrics",
    "MultiTenantRouteOutput",
    "MultiTenantRouterConfig",
    "MultiTenantSlotGuard",
    "PendingRequest",
    "RequestExpertProfile",
    "SlotAccessStats",
    "SlotGuardConfig",
    "StockLFUSlotCache",
    "SubmodularSlabResult",
    "bitset_popcount",
    "bool_mask_to_bitset",
    "evaluate_five_family_multi_tenant_suite",
    "evaluate_real_deepseek_multi_session_trace",
    "generate_calibrated_multi_domain_workload",
    "load_five_family_trace_specs",
    "simulate_multi_tenant_workload",
]
