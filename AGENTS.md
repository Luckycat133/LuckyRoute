# LuckyRoute

Memory-constrained MoE + MTP speculative decoding routing/prefetch acceleration on Apple Silicon unified memory (targeting MLSys/ASPLOS/OSDI/arXiv).

- **Standalone paper scope:** LuckyRoute paper is standalone; cross-device RSI dynamic deployment (`docs/RSI_ARCHITECTURE_SPEC.md`) is Future Work / follow-up paper.
- **Canonical naming:** Always use `DeepSeek-V4.1`, `NemoChonk-Nano-95B`, `Qwen4-35B-A3B`, `GLM-5.3-Flash`. Never leak internal experiment IDs (`E0`..`E18`, `S0`, `B1`, `R8`..`R15`, `v1`..`v4`, `P1`/`P2`, `joint_fast_v2`, `lucky_pareto_v4`) into paper prose, tables, or public docs.
- **Evidence separation:** Strictly separate live GPU hardware numbers from CPU trace simulations and memory-constrained emulations in all tables and text. Never fabricate measurements.
- **GPU safety:** Never run full-model GPU benchmarks directly without `scripts/quiet_gpu_runner.sh` (auto-pauses and restores Darkbloom). Routine unit tests must stay CPU-only or <50 MB VRAM.
- **Public repo hygiene:** Never commit private home paths, API keys, or local network routes.

## Verification Commands

- Isolated Python 3.11 pytest: `/opt/homebrew/opt/omlx/libexec/bin/python3 -m pytest` (with `py311_pytest` on `PYTHONPATH`)
- Paper build: `tectonic docs/paper/luckyroute_paper.tex` (require 0 errors, 0 undefined refs/cites)
- Repro verification: `bash scripts/reproduce_paper.sh --cpu-only` and `python3 scripts/verify_pricing_table.py`
