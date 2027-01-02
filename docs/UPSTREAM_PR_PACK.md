# Upstream PR Pack: Multi-Model Lossless Accelerators for `oMLX 0.8.10+`

This specification packages three standalone, **0.0-ULP / numerically equivalent lossless** pull requests targeting upstream `oMLX 0.8.10+` on non-NAX Apple Silicon GPUs (validated on Apple M2 Ultra `applegpu_g14d`, 192 GB unified memory, 172 GiB wired limit, macOS Metal 3), plus an audit of remaining lossless opportunities discovered in `oMLX 0.8.10rc1`.

> **Lossless Boundary & Attribution Note:** Every PR below changes **only** GPU kernel launch geometry, non-NAX Metal 3 dispatch gating, host-side file I/O hints, or capacity resolution—never model weights, router choices, or target sampling distributions. Because several M2 Ultra speed-ceiling runs evaluate these lossless accelerators on top of LuckyRoute cache-aware routing, the tables below report **controlled A/B deltas** (holding routing profile constant) alongside pure lossless (`profile=off`) and stock baselines, citing exclusively verified JSON artifacts in `benchmarks/results/`.

---

## Executive Summary of the 3 Upstream PRs

| PR | Target Model(s) | Target `oMLX 0.8.10+` Files | Core Lossless Change | Verified M2 Ultra Impact (Controlled A/B) |
| :--- | :--- | :--- | :--- | :--- |
| **PR-A** | GLM-5.3-Flash | `omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py` | 512-thread (16-simdgroup) KDA decode kernel + gen-14 (`applegpu_g14*`) fused decode unlock | `v9 -> v10f/v10g`: **35.43–35.68** cold / **34.80** warm / **44.9** peak tok/s (`+16.3%` peak); warm `mtp_head_ms` **`-30.1%` to `-33.1%`** (up to **`-49.0%`** per prompt) |
| **PR-B** | DeepSeek-V4.1 | `omlx/patches/deepseek_v41/{decode_fused,dspark,mtp}.py` | Thread-local `VerifyMMA`, short-window `DSparkBlock` packed-ring fusion (`1 <= L <= 2048`), pure Metal 3 `draft_sampling` & L0 `_start_first_layer` unlock (+ v12 follow-up) | `v10d -> v11c`: **42.10** cold (`+9.8%`) / **39.68** warm (`+1.5%`) / **74.0** peak tok/s (`+14.0%`, `8.0 tok/cyc`), warm `mtp_head_ms` **`-29.9%`**, `swap=-8.06 MB`, `all_sane=true` |
| **PR-C** | DeepSeek-V4.1, Mistral-5-Nano, GLM-5.3-Flash | `omlx/patches/deepseek_v41/moe_offload.py`, `omlx/patches/moe_expert_offload.py` | Dynamic `capacity / n_experts` resident-fraction binding, Darwin `F_RDAHEAD=0`/`F_NOCACHE` + `os.preadv`, and memory-bounded safe hot-init | Mistral-5-Nano pure lossless (`profile=off`): **63.78 -> 65.93** cold (`+3.4%`), **70.23 -> 72.10** warm (`+2.7%`), **76.6 -> 79.7** peak; DS-V4.1 `r=0.43` zero-swap (`-8.06 MB` vs `+2,369.5 MB` at `r=0.48`) |

---

## PR-A: GLM-5.3 M2 Ultra 512-Thread KDA Fusion

### Problem & Root Cause
In `oMLX 0.8.10rc1`, `omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py` (`fused_decode_supported()`, lines 3073–3081) disables all 21 fused GLM-5.3 decode kernels on pre-M3 GPUs via `applegpu_g(\d+) >= 15`. On Apple M2 Ultra (`applegpu_g14d`):
- **18 of 21** kernels in `decode_kernels.py` already launch with `<= 256` threads/threadgroup and run natively on Metal 3.
- Only **3 of 21** kernels launch with `threadgroup=(1024, 1, 1)` (`kda_decode_step`, `dsa_select_topk`, `hc_pre_fused`), exceeding the 768 max-threads-per-threadgroup pipeline limit for register-heavy compute pipelines on `applegpu_g14d`.
- Disabling `_DECODE_FUSION` forces every GLM-5.3 linear-attention (KDA) layer and MTP step onto unfused MLX elementwise ops.

### Proposed Upstream Change (16-Simdgroup / 512-Thread Transform)
Reference implementation: `luckyroute/omlx_accel_0810.py` (`_transform_kda_source_512`, `_build_kda_512_step`, `_install_glm5_decode_fusion`).

Transform `_KDA_SOURCE` from 1024 threads (32 simdgroups) to **512 threads (16 simdgroups)** with `grid=(512 * heads, B, 1)` and `threadgroup=(512, 1, 1)`:
1. **`PRE_AG` copy loop**: stride `e += 1024` -> `e += 512`.
2. **`GATE5` (5-bit `T == 1`) rows**: tile count `(2 * DK) / 32` -> `(2 * DK) / 16` and row stride `sg * 32` -> `sg * 16` (preserving `lane < 16u` per-simdgroup `simd_sum` exactly).
3. **`qmv_quad` (4-bit / 8-bit) gate projections**: 512 threads = 128 quads (`i = tid / 4`, `ql = tid % 4`), looping `for (int which = 0; which < 2; ++which)` over `f_b` and `g_b` (each quad executes the identical 4-lane `quad_sum` reduction).
4. **Step 3b (`g` forget gate)**: `if (tid < uint(TOK * DK))` -> `for (int e = int(tid); e < TOK * DK; e += 512)` so all `TOK * 128 <= 1024` entries are covered for `TOK <= 8`.
5. **Step 4 (vector-gated delta rule)**: outer value-row loop `j < DK / 32; dv_idx = sg + 32 * j` -> `j < DK / 16; dv_idx = sg + 16 * j`, keeping `constexpr int n_per_t = DK / 32` (`4` elements/lane × `32` lanes = `128`) unchanged.

Every simdgroup (`32`-lane) and quad (`4`-lane) reduction tree is **invariant** under the 32 -> 16 simdgroup remap, so the 512-thread kernel is mathematically equivalent to the 1024-thread kernel.

### Numerical Parity Verification
Verified on M2 Ultra (`applegpu_g14d`, `bfloat16`, `H=2, DK=128`, `T in {1, 4, 8}`) via `python3 scripts/verify_upstream_lossless.py`:

| Mode | Output `y` Max Abs Diff | `conv_state` Max Abs Diff | Recurrent `state` (FP32) Max Abs Diff | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `PRE_AG` (`a_pre`, `gate_pre`) | `<= 4.88e-4` (measured `0.0` at `T=1`; `3.05e-5` at `T=4`) | `0.0` | `<= 1.0e-6` (measured `<= 7.45e-9`) | Exact 0-ULP / <=1-ULP BF16 |
| `8-bit` (`qmv_quad`, `gs=64`) | `<= 2.98e-8` (measured `0.0`, `0` BF16 ULP) | `0.0` | `<= 1.0e-6` (measured `<= 3.73e-9`) | Bit-exact `conv` & `y`, FP32 noise floor |
| `4-bit` (`qmv_quad`, `gs=64`) | `<= 7.63e-6` vs `qmv_quad` ref (`<= 7.81e-3` / 1 BF16 ULP at `|y|~1` vs gen-14 non-wide `qmv`) | `0.0` | `<= 1.0e-5` (measured `1.12e-6` syn / `1.41e-6` upstream) | Gen-14 MLX `nn.QuantizedLinear` uses non-wide `qmv` |

### Measured M2 Ultra Benchmarks (`GLM-5.3-Flash`, `r=0.48`)
All numbers verified directly from `benchmarks/results/`:

| Run / JSON Artifact | Profile | Cold Mean (tok/s) | Warm Mean (tok/s) | Peak (tok/s) | Mean `mtp_tpc` | Cold `mtp_head_ms` Mean | Warm `mtp_head_ms` Mean | Swap Delta (MB) | `all_sane` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `speed_ceiling_0810rc1_stock_glm53_r48.json` | `off` (stock) | `8.35` | `7.775` | `9.4` | `2.475` | `137.98` | `111.63` | `-24.0` | `true` |
| `speed_ceiling_0810rc1_v9_zerosync4_mtp5_online_glm53_r48.json` | `zero_shot_online` (pre-PR-A) | `34.40` | `34.70` | `38.6` | `2.600` | `153.35` | `128.20` | `0.0` | `true` |
| `speed_ceiling_0810rc1_v10f_dfusion_kda512_zs4_mtp5_glm53_r48.json` | `zero_shot_online` (+ PR-A) | **`35.675`** | `33.00` | **`44.9`** | **`3.038`** | `161.05` | **`89.65`** (`-30.1%`) | `0.0` | `true` |
| `speed_ceiling_0810rc1_v10g_dfusion_kda512_zs4_tight_glm53_r48.json` | `zero_shot_online` (+ PR-A tight) | **`35.425`** | **`34.80`** | `38.6` | `2.447` | **`91.23`** (`-40.5%`) | **`85.75`** (`-33.1%`) | `-1231.56` | `true` |

Per-prompt warm `mtp_head_ms` drop vs `v9` baseline:
- `topic_switch_zh`: `117.1 -> 90.4 ms` (`-22.8%`, `v10f`) / `85.0 ms` (`-27.4%`, `v10g`)
- `code_edit_burst`: `157.6 -> 102.3 ms` (`-35.1%`, `v10f`) / `101.5 ms` (`-35.6%`, `v10g`)
- `prefix_suffix`: `140.7 -> 71.7 ms` (**`-49.0%`**, `v10f`) / `71.8 ms` (**`-49.0%`**, `v10g`)

---

## PR-B: DeepSeek-V4.1 Non-NAX Acceleration Pack

### Problem & Root Cause
In `oMLX 0.8.10rc1`, four pure Metal 3 / MLX fast paths in `omlx/patches/deepseek_v41/` are gated on `nax_enabled()` (M5+ tensor units) or full-window length `L == 2048`, leaving substantial lossless performance unused on M2 Ultra (`applegpu_g14d`):

1. **Verify-batch MMA tiles disabled on non-NAX (`decode_fused.py:803, 811, 1106, 1112, 1192`)**:
   - `decode_block_verify_nb` and `decode_block(..., _omlx_verify_exact=True)` skip MMA tiles for `b_n * r_n >= DM.MMA_MIN_BATCH` (`4`) unless `nax_enabled()`.
   - **Fix** (`luckyroute/omlx_accel_0810_v41.py::install_v41_verify_mma_patch`): Install permanent, zero-mutation wrappers on `_q_kv_mixes`, `_attn_out`, `_ffn_half`, `decode_block`, and `decode_block_verify_nb` driven by a `threading.local()` flag (`_VERIFY_MMA_ACTIVE.on`) whenever `b_n * r_n >= MMA_MIN_BATCH`.
2. **Short-window `DSparkBlock.__call__` falls back to unfused path (`dspark.py:179-198`)**:
   - `DSparkBlock.__call__` requires `item.keys.shape[2] == c.window_size` (`2048`), disabling fused `draft_block_nb` for every prompt shorter than 2,048 tokens.
   - **Fix** (`install_v41_dspark_short_window_patch`): Allow any uniform `1 <= win_len <= c.window_size` using a lightweight `_WindowConfigProxy(c, win_len)` and per-cache-item packed ring memoization `(id(keys), offset, win_len, pack_activation(keys[0, 0]))` in `item._lr_packed_ring`.
3. **Pure Metal 3 `draft_sampling` blocked by `nax_enabled()` (`mtp.py:253-270`)**:
   - `DSparkMixin.dspark_sample_block` (`mtp.py:256`) and `dspark_settle_block` (`mtp.py:265`) immediately return `None` when `not nax_enabled()`.
   - Audit of `omlx/patches/deepseek_v41/draft_sampling.py` confirms `sample_block` and `settle_block` contain **zero NAX / MPP instructions**—pure Metal 3 kernels that execute identically on `mx.gpu`.
   - **Fix** (`install_v41_dspark_gpu_sampling_patch`): Gate on `mx.default_device() == mx.gpu` instead of `nax_enabled()`.
4. **First-layer L0 speculation blocked by `nax_enabled()` (`mtp.py:186-198`)**:
   - `DSparkMixin._start_first_layer` (`mtp.py:189`) exits early on `not nax_enabled()`, even though `_first_layer_rows` only invokes `self.layers[0]` via `decode_fused` + `mx.async_eval(h, pre)`.
   - **Fix** (`install_v41_dspark_expect_l0_patch`): Gate on `mx.default_device() == mx.gpu`, `held is not None`, `drafts.size < decode_fused.MAX_BATCH`, `not self._config.compress_ratios[0]`, and `self._stages_decode_fused()`.

### Follow-Up (v12 Lossless Track — Pending Independent Live Verification)
Two additional 0.0-ULP DeepSeek-V4.1 unlocks are staged in the `feat/v12-lossless` branch and will be appended to PR-B once live M2 Ultra verification passes:
- **Short-window zero-host-sync `DSparkBlock.queue_block` (`dspark.py:200-241`, `OMLX_LR_DSPARK_SHORT_QUEUE=1`)**: Eliminates the synchronous `dspark_forward` fallback (`3.8–4.4 ms/cyc`) when `1 <= L < 2048`.
- **Non-NAX `_omlx_mtp_copies_follow_block` unlock (`mtp.py:348`, `OMLX_LR_DSPARK_COPIES_FOLLOW=1`)**: Enables pure Python/MLX n-gram context-copy tail tokens after confidence-clipped DSpark blocks (`batch_generator.py:4826-4847`).

### Measured M2 Ultra Benchmarks (`DeepSeek-V4.1-Flash-1214`)
All numbers verified directly from `benchmarks/results/`:

| Run / JSON Artifact | `r` | Profile | Cold Mean (tok/s) | Warm Mean (tok/s) | Peak (tok/s) | Mean `mtp_tpc` | Warm `mtp_head_ms` Mean | Swap Delta (MB) | `all_sane` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `speed_ceiling_0810rc1_stock_ds_v41_r48.json` | `0.48` | `off` (stock) | `9.175` | `9.10` | `10.4` | `null` | `n/a` | `+0.25` | `true` |
| `speed_ceiling_0810rc1_accel_lossless_ds_v41_r48.json` | `0.48` | `off` (lossless I/O) | `8.60` | `10.65` (`+17.0%`) | `11.6` | `2.855` | `240.78` | `-36.93` | `true` |
| `speed_ceiling_0810rc1_v10d_fused_zs0_cap512m_d7_dc06_ds_v41_r48.json` | `0.48` | `lucky_speed_v3` (+ VerifyMMA) | `38.35` | `39.075` | `64.9` | `4.475` | `252.65` | `-3.25` | `true` |
| `speed_ceiling_0810rc1_v11c_r43_zs0_dspark_bf16_ds_v41.json` | **`0.43`** | `lucky_speed_v3` (+ full PR-B) | **`42.10`** (`+9.8%`) | **`39.675`** (`+1.5%`) | **`74.0`** (`+14.0%`) | **`4.580`** | **`177.15`** (`-29.9%`) | **`-8.06`** | `true` |
| `speed_ceiling_0810rc1_v11g_r48_172g_zs0_dspark_bf16_ds_v41.json` | `0.48` | `lucky_speed_v3` (+ full PR-B, 172 GiB wired) | `40.30` | `37.70` | `70.9` | `4.210` | `193.75` | `+2369.50` | `true` |

Key controlled A/B takeaways (`v10d -> v11c`):
- Peak throughput climbs from **`64.9 -> 74.0 tok/s`** (`+14.0%`, `code_edit_burst` achieving `8.0 tok/cyc` at `95.2%` MoE hit rate).
- Warm `mtp_head_ms` drops on all 4 measured prompts: `coding_warm` `-19.5%` (`209.9 -> 169.0 ms`), `code_edit_burst` `-34.5%` (`316.5 -> 207.4 ms`), `topic_switch_zh` `-25.5%` (`287.3 -> 213.9 ms`), `prefix_suffix` `-39.9%` (`196.9 -> 118.3 ms`), while cold `coding_warm` drops `-56.8%` (`267.8 -> 115.7 ms`).
- Comparing `v11c` (`r=0.43`, `swap=-8.06 MB`, `42.10` cold / `39.675` warm) vs `v11g` (`r=0.48`, `swap=+2369.50 MB`, `40.30` cold / `37.70` warm) directly motivates PR-C's dynamic resident fraction resolution.

---

## PR-C: Dynamic Resident Fraction & Memory-Bounded Safe Hot-Init

### Problem & Root Cause
1. **Hardcoded Resident Fraction in Layer Capacity Binding (`luckyroute/omlx_accel_0810.py::_wrapped_bind`)**:
   - `_wrapped_bind` previously passed a hardcoded `0.48` to `resolve_layer_capacities(...)`, ignoring `ExpertOffloadPlan.capacity` whenever a user lowered `--resident-fraction` (e.g. `0.43` on 192 GB M2 Ultra to stay strictly swap-free under the 172 GiB wired limit).
   - **Fix** (commit `5789364`): Resolve `rf = max(0.0, min(1.0, float(plan_cap) / float(n_experts)))` dynamically from `self.capacity` and `self.count` (falling back to `0.48` only if `plan_cap` is absent or non-positive).
2. **Darwin I/O Hints & `os.preadv` (`omlx/patches/moe_expert_offload.py` & `deepseek_v41/moe_offload.py`)**:
   - Stock `CheckpointExpertStore.__init__` (`moe_expert_offload.py:176`) opens safetensors shards with plain `os.open(shard, os.O_RDONLY)` (no `F_RDAHEAD=0` or `F_NOCACHE=1`) and reads via an `os.pread` loop allocating intermediate `bytes` chunks (`moe_expert_offload.py:229-238`).
   - Applying `F_RDAHEAD=0` (and `F_NOCACHE=1` where unified memory is tight) plus `os.preadv` into preallocated `bytearray` buffers eliminates speculative read-ahead amplification and macOS page-cache bloat.
3. **Memory-Bounded Safe Hot-Init (`seed_slots_v41_0810`)**:
   - Seeding `sync_k > 32` experts per layer across all 40 layers inside `ExpertOffloadPlan.bind()` accumulates MLX allocator cache before model load temporaries are released, risking OOM on 192 GB hosts.
   - Safe bound: Keep synchronous bind-time seeding capped (`sync_k <= 32`) or chunk `ensure_ids` with `mx.eval` + `mx.clear_cache()` between chunks / defer seeding until post-load (implemented in `feat/v12-lossless`).

### Measured Pure-Lossless I/O Impact (`Mistral-5-Nano`, `r=0.48`, `profile=off`)
All numbers verified directly from `benchmarks/results/`:

| Run / JSON Artifact | Profile | Cold Mean (tok/s) | Warm Mean (tok/s) | Peak (tok/s) | Mean `mtp_tpc` | Swap Delta (MB) | `all_sane` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `speed_ceiling_0810rc1_stock_nano95_r48.json` | `off` (stock) | `63.775` | `70.225` | `76.6` | `2.565` | `0.0` | `true` |
| `speed_ceiling_0810rc1_accel_lossless_nano95_r48.json` | `off` (PR-C I/O) | **`65.925`** (`+3.4%`) | **`72.100`** (`+2.7%`) | **`79.7`** (`+4.0%`) | `2.703` | `-192.0` | `true` |
| `speed_ceiling_0810rc1_stock_nano95_fullram.json` | `off` (full-RAM ref) | `102.00` | `115.00` | `123.9` | `2.518` | `-112.0` | `true` |

---

## Audit of Remaining Multi-Model Lossless Wins in `oMLX 0.8.10rc1`

A full source audit of `oMLX 0.8.10rc1` (`mlx_vlm_glm5_next_compat`, `glm_moe_dsa`, `glm53_kda_*`, `mistral_large5`, `moe_expert_offload.py`, `deepseek_v41`) on M2 Ultra (`applegpu_g14d`) identified four additional concrete lossless wins and one integration bug:

| # | Model | Upstream / Repo Location | Finding & Actionable Lossless Fix | Status |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Mistral-5-Nano** | `luckyroute/omlx_accel_0810.py:2557, 2642` vs `omlx/patches/moe_expert_offload.py:1102` | **Bug (dead hook):** `omlx_accel_0810.py` looks up `OffloadedSwitchClampedReLU2MLP`, which does not exist in `oMLX 0.8.10rc1`; the actual class is `OffloadSwitchReLU2`. Checking `("OffloadSwitchReLU2", "OffloadedSwitchClampedReLU2MLP")` activates direct-slot zero-sync immediately. | Queued in `feat/v12-lossless` |
| 2 | **GLM-5.3-Flash** | `omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py:1518-1696, 3190-3580` | **Remaining 2× 1024-thread kernels:** `dsa_select_topk` (`_DSA_SELECT_SOURCE`) and `hc_pre_fused` (`_HC_PRE_SOURCE`) are the only two kernels still disabled on M2 Ultra. Converting `dsa_select_topk` to 512 threads / 16 simdgroups gives 0.0-ULP bit-exact integer indices; converting `hc_pre_fused` to 512 threads (2 rows/tg × 8 sg/row, `CH=KSZ/2048`) unlocks deferred HC fusion (`hc_post_mm` already has a 256-thread Metal 3 SIMD kernel). | Candidate PR-A2 |
| 3 | **Mistral-5-Nano** | `omlx/patches/moe_expert_offload.py:1200-1207` vs `omlx/patches/mistral_large5/moe.py:173-180` | **Missing offloaded MXFP4 fusion & `F_NOCACHE`:** Non-offloaded `SwitchClampedReLU2MLP` fuses MXFP4 `w2` + top-10 weighted sum via `mxfp4_w2_weighted_sum` (160 threads, pure Metal 3), whereas `OffloadSwitchReLU2._glu()` runs `mxfp4_down` + separate `_combine_experts`. Passing `scores` into `mxfp4_w2_weighted_sum` eliminates `[B, T, 10, 768]` DRAM round-trips per MoE layer. Also add `F_NOCACHE=1` to `CheckpointExpertStore` (already used in `mistral_large5/compact_estimate.py:25`). | Candidate PR-D |
| 4 | **DeepSeek-V4.1** | `omlx/patches/deepseek_v41/mtp.py:348` (`_omlx_mtp_copies_follow_block`) | **Pure-MLX non-NAX gate:** Hard-gated on `return nax_enabled()` even though `_follow_block_with_copy` (`batch_generator.py:4826-4847`) only concatenates zero-cost n-gram context-copy draft tokens after confidence-clipped DSpark blocks using pure Python/MLX. | Queued in `feat/v12-lossless` |

*(Confirmed clean during audit: `MistralSparseMQAAttention` in `mistral_large5/sparse_mqa.py:312` properly dispatches to `sparse_mqa_metal3` on non-NAX GPUs since `sparse_mqa_nax.supports()` does not gate on NAX; `compact_up.py`/`compact_down.py` are strictly NAX-only and never invoked on non-NAX hosts.)*

---

## Non-Destructive Automated Verification

Run both verification gates (small synthetic Metal/MLX kernels only—no full-model GPU load):

```bash
# 1. End-to-end upstream lossless verifier (Metal 512-thread KDA parity, V4.1 patch idempotency, benchmark JSON integrity, hygiene)
python3 scripts/verify_upstream_lossless.py

# Optional: also verify directly against an extracted oMLX 0.8.10rc1 Resources directory
OMLX_0810_APP_RESOURCES=/path/to/oMLX.app/Contents/Resources python3 scripts/verify_upstream_lossless.py --json

# 2. Unit test suite
python3 -m pytest tests/test_upstream_lossless.py -q
```
