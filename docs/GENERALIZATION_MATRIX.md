# Cross-Architecture Generalization Matrix (`moe-hotroute`, Dec 2026)

Late-2026 frontier open-weight sparse MoE models converge on ultra-sparse expert banks + hybrid attention + native MTP speculative decoding. Testing across these distinct families proves HotRoute's **depth-sensitivity law**, **dynamic functional redundancy**, and **fused Batch-Union + Rank-0 routing** generalize beyond DeepSeek:

| Model Family (2026 Frontier) | Total / Active Params | MoE Topology | Attention & Residual | Native MTP / Spec | Role in Paper Matrix |
|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** *(Done — Primary)* | ~475 GB (MXFP4/8) | **384 routed**, **top-6**, shared expert, `sqrtsoftplus` | MLA + Sparse CSA2, mHC-4 | Native DSpark MTP (depth up to 7) | Real physical 475 GB > 192 GB RAM offload on M2 Ultra (zero simulation). |
| **Mistral 5 Flash / Nano** (`NemoChonks`) | **422B / 24B** (Flash) or **95B / 7B** (Nano) | **512 routed**, **top-10**, shared expert, **Shortcut MoE** | Hybrid DeltaNet + Softmax (1M ctx) | Native **3-step MTP** | Extreme **512E / top-10** fan-out (up to 40 distinct experts/layer per verify cycle); distinct Shortcut-MoE + DeltaNet architecture. Nano (95B) allows fast controlled offload (`0.35 / 0.50`). |
| **GLM-5.3-Flash** | **320B / 18B** | Fine-grained sparse MoE (`GlmMoeDsaConfig` / `glm5_next`) | Hybrid **KDA** + **DSA/MLA** (1M ctx), mHC | Speculative / MTP | Independent 320B frontier family (`182 GB` 4-bit / `320+ GB` FP8) for high-bit offload. |
| **Qwen4-35B-A3B** | **35B / 3.8B** | Fine-grained MoE + PLE (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) | Gated DeltaNet + QSA (1M ctx) | Native **MTP** | Fast-download consumer-Mac (16–24 GB RAM) controlled offload testbed (`resident=0.35 / 0.50`). |
| **DeepSeek-V4.1 1-bit GGUF** (`B1_ds_1bit_gguf`) | ~233 GB (`UD-IQ1_S`) | Extreme 1-bit quantization baseline (`llama.cpp`) | Same DeepSeek-V4.1 base | No native DSpark | Quality-vs-Speed comparison: full-precision MXFP4/8 + HotRoute vs. destructive 1-bit quantization. |

## Model-Agnostic Runtime Interface (`moe_hotroute/adapters/`)
Our fused Metal kernel `hotroute_spec_batch_union` is already templated on `NE` and `TOPK`, so plugging in any new MoE architecture requires only `< 50` lines of adapter glue:
1. `iter_moe_layers(model)` -> yields `(lid, gate_module, slot_table_mx, expert_slots_obj)`
2. `compute_gate_scores(gate, x)` -> returns unperturbed `scores [NB, NE]` and `base_bias [NE]`
3. `route_hook`: invokes `HotRouteRuntime.route_speculative_batch_union(...)` (`NE=128/256/384/512`, `TOPK=6/8/10`)
4. `prefetch_hook`: invokes `HotRouteRuntime.adjust_next_scores(lid, x, zs_scores, horizon=1|2)` (Head 2 v2 DirectLogitRes) conditioned on `effective_bias(lid+m)`
