"""Generalization evaluation across offloaded MoE model families.

Thin facade preserving 100% of public and internal exports while delegating
implementations to cohesive submodules under ``luckyroute._generalize_*``.
"""

from __future__ import annotations

from ._generalize_eval_core import (
    _build_pareto_schedules,
    _compute_layer_hot_and_embs,
    _export_luckyroute_bundle,
    _run_head2_v2_eval,
    load_frontier_model,
)
from ._generalize_glm import _Glm5NextTensorStore, _run_glm5_next_streaming_study
from ._generalize_mistral import _run_mistral5_streaming_study
from ._generalize_runner import main, run_generalization_study
from ._generalize_store import (
    EVAL_CORPUS_TEXTS,
    OUT_DIR,
    REPO_ROOT,
    _M5_FLOAT32_SUFFIXES,
    _M5_FUSED_PART_RE,
    _M5_PACKED_EXPERT_RE,
    _M5_SKIP_PREFIXES,
    _M5_SUBLAYER_RE,
    _Mistral5TensorStore,
    _ST_DTYPE_TO_NP,
    _build_corpus_ids,
    _infer_m5_quant_spec,
    _kl_and_agree,
    _next_token_ppl,
    _pread_tensor_nocache,
)

__all__ = [
    "EVAL_CORPUS_TEXTS",
    "OUT_DIR",
    "REPO_ROOT",
    "load_frontier_model",
    "main",
    "run_generalization_study",
]

if __name__ == "__main__":
    main()
