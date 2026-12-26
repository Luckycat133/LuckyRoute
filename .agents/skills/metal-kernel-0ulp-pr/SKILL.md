---
name: metal-kernel-0ulp-pr
description: Cross-backend Apple Silicon Metal kernel optimization and upstream PR playbook (omlx, mlx-lm, llama.cpp, mlx-vlm, vllm-metal) enforcing 0.0-ULP correctness, interleaved A/B timing, and maintainer etiquette.
---

# Metal Kernel 0-ULP PR Playbook

- **Correctness gate:** Require `0.0-ULP` bit-exactness (`mx.array_equal == True` or `160/160` exact greedy token parity via `bench_upstream_prs.py`) before any benchmark claim; isolate changes cleanly (e.g., avoid altering Split-K reduction order or `_aq_dtype` when pursuing bit-exactness).
- **Benchmark discipline:** Always run interleaved A/B timing to cancel thermal throttling, use `<50 MB` GPU unit tests for fast iteration, and report exact shapes and hardware.
- **Apple Silicon Gen-14 / Ultra lessons:**
  - **Register-pressure relief:** `llama.cpp` `half4x4` dequant on `rt==2` `q6_K`/`q8_0` lifts `th_max` `384 -> 448/512` for `+21-22%` in 10 net lines; scope away from `f16`/`iq4_nl`/`q2_K` where `half4x4` regresses.
  - **Tiling sweet spots:** `mlx-lm` `BitLinear` `BM in {1,2,4} x RN in {1,2}` with `packed_uchar4` and `tg4` yields `1.05x-2.46x`; avoid `BM=8` register spill.
  - **Occupancy & deduplication:** GPU SIMD-group occupancy gating on `B=1` prefill (`mlx-lm` `gated_delta`) and zero-spill deduplicated MXFP4 MoE (`omlx`).
- **Upstream PR rules & etiquette:** Check `CONTRIBUTING.md` and bot policies (`ggml-org/llama.cpp` 1 open non-draft PR limit for new contributors + PR template; `jundot/omlx` human-authored `## TL;DR` + human checkbox; never forge human attestations).
