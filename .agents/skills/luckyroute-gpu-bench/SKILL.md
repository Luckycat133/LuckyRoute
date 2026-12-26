---
name: luckyroute-gpu-bench
description: Verified Apple Silicon MoE GPU benchmarking playbook for LuckyRoute, covering quiet GPU execution, macOS swap hygiene, hot-path sync guards, dual-hardware verification, and paper/artifact sync.
---

# LuckyRoute GPU Benchmark Playbook

- **Quiet runner wrapper:** Always wrap full-model live runs with `scripts/quiet_gpu_runner.sh` (checks/pauses Darkbloom cleanly and restores on exit trap).
- **macOS swap hygiene gate:** Cap `OMLX_V41_HOT_INIT_K <= min(288, int(384 * resident_fraction) - 8)` (e.g., `176` at `r=0.48`), set `OMLX_V41_HOT_INIT_ASYNC=0`, use an isolated temporary base-path with `memory_guard_tier='aggressive'`, and log `sysctl -n vm.swapusage` before and after every mode to catch encrypted macOS swap throttling (~3.5 GB/s -> 0.7 GB/s NVMe cliff).
- **Hot-path GPU/CPU sync guard:** `PREFILL_BATCH_THRESHOLD = 16`; never call `np.asarray` on `mx.array` during prefill batches; distinguish route counts (`nb * topk`) vs token counts (`hidden.shape[0]` or `scores.shape[0]`).
- **Dual-hardware verification:**
  - M2 Ultra 192 GB: `scripts/bench_vnext_e2e.py --full-stack`
  - M5 Pro 64 GB: `scripts/m5_pro_setup_and_bench.sh all` -> `benchmarks/results/m5_pro_64g_live_ab.json`
- **Post-run formatting & sync:** `scripts/format_live_e2e_table.py` -> `docs/paper/luckyroute_paper.tex` -> `tectonic` -> GitHub push -> public Google Drive in-place update.
