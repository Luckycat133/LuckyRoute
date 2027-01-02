"""Multi-Tenant Expert-Affinity Request Co-Scheduling & Shared-Slot Continuous Batching."""
from __future__ import annotations

from luckyroute._batch_helpers import (
    REPO_ROOT, AffinitySchedulerConfig, BatchSelectionResult, ExpertProfileConfig,
    FamilyTraceSpec, MultiDomainWorkload, MultiTenantMethodMetrics, MultiTenantRouteOutput,
    MultiTenantRouterConfig, PendingRequest, RequestExpertProfile, SlotAccessStats,
    SlotGuardConfig, SubmodularSlabResult, _POPCOUNT_LUT, _SPLITMIX_C1, _SPLITMIX_M1,
    _SPLITMIX_M2, _UINT64_MAX, _splitmix64_hash_matrix, bitset_popcount, bool_mask_to_bitset,
)
from luckyroute._batch_affinity import AffinityBatchScheduler, VIPSlotQuotaAccessStats, VIPSlotQuotaConfig, VIPSlotQuotaGuard
from luckyroute._batch_union_router import MultiTenantBatchUnionRouter, MultiTenantSlotGuard, StockLFUSlotCache
from luckyroute._batch_eval import (
    _paired_bootstrap_ratio_ci, _paired_bootstrap_rel_reduction_ci, _step_latency_ms,
    evaluate_five_family_multi_tenant_suite, evaluate_real_deepseek_multi_session_trace,
    generate_calibrated_multi_domain_workload, load_five_family_trace_specs, simulate_multi_tenant_workload,
)

__all__ = [
    "AffinityBatchScheduler", "AffinitySchedulerConfig", "BatchSelectionResult", "ExpertProfileConfig",
    "FamilyTraceSpec", "MultiDomainWorkload", "MultiTenantBatchUnionRouter", "MultiTenantMethodMetrics",
    "MultiTenantRouteOutput", "MultiTenantRouterConfig", "MultiTenantSlotGuard", "PendingRequest",
    "RequestExpertProfile", "SlotAccessStats", "SlotGuardConfig", "StockLFUSlotCache", "SubmodularSlabResult",
    "VIPSlotQuotaAccessStats", "VIPSlotQuotaConfig", "VIPSlotQuotaGuard", "bitset_popcount", "bool_mask_to_bitset",
    "evaluate_five_family_multi_tenant_suite", "evaluate_real_deepseek_multi_session_trace",
    "generate_calibrated_multi_domain_workload", "load_five_family_trace_specs", "simulate_multi_tenant_workload",
]
