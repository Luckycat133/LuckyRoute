# LuckyRoute Second-Platform Runbook: M5 Pro 64 GB Mac mini

This runbook validates **LuckyRoute** on a second physical Apple Silicon hardware tier: **Mac mini (M5 Pro, 64 GB unified memory, 307 GB/s, NAX matrix accelerators)** running **`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`** (`54.46 GiB` on disk).

Because macOS defaults to `~48 GiB` wired GPU memory (`75%` of 64 GB RAM; `56 GiB` max with `sysctl iogpu.wired_limit_mb=57344`), the `54.46 GiB` checkpoint **physically cannot fit in wired RAM alongside KV cache and OS memory** — making it a genuine consumer-workstation SSD-offload regime (`resident_fraction = 0.65–0.72`).

---

## 1. Prerequisites on M5 Pro 64 GB

1. **Install/Upgrade `oMLX >= v0.8.9`** (includes upstream `#6717` native NemoChonk Nano MoE expert offload, `#6753` packed MXFP4, and `#6776` compiled GDP decode on M5 NAX GPUs):
   ```sh
   brew upgrade omlx || brew install omlx
   omlx --version   # verify >= 0.8.9
   ```
   *(Note: Do NOT upgrade `oMLX` on the M2 Ultra Mac Studio without porting our `deepseek_v41` R10 patches; installing fresh `v0.8.9` on the M5 Pro Mac mini is completely clean and isolated.)*

2. **Sync the `moe-hotroute` repo & model weights** (fast local LAN/Thunderbolt `rsync` from M2 Ultra avoids re-downloading 58.5 GB!):
   ```sh
   # Option A (Fast LAN / Thunderbolt copy from M2 Ultra):
   rsync -av --progress <m2-ultra>:/Users/Shared/projects/moe-hotroute/ ~/projects/moe-hotroute/
   rsync -av --progress <m2-ultra>:/Volumes/Models/omlx-models/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/ \
     ~/omlx-models/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/

   # Option B (Direct HuggingFace download on M5 Pro):
   bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh download
   ```

---

## 2. Execution Sequence (1 Command per Stage)

```sh
# Stage 0: Verify hardware, wired limit, and oMLX >= 0.8.9
bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh check

# Stage 1: Exact F_NOCACHE cross-arch characterization at r=0.65 (48 GiB default) & r=0.72 (56 GiB sysctl)
# Peak RAM < 4.5 GB; produces artifacts/generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_m5pro_r065.json & _r072.json
bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh generalize

# Stage 2A: Live physical SSD-offload baseline on default 48 GiB wired cap
bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh live-ab

# Stage 2B (Optional): Repeat with 56 GiB wired GPU cap (matches M2 Ultra's tuned sysctl methodology)
sudo sysctl iogpu.wired_limit_mb=57344
bash ~/projects/moe-hotroute/scripts/m5_pro_setup_and_bench.sh live-ab
```

---

## 3. Expected Offline Targets (Already Verified on M2 Ultra at `r=0.72`)

From `artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json` (identical 28-MoE-layer 512E/top-10 architecture):
- **Depth-Sensitivity Decay**: **`108.86×`** max/min (`21.83×` shallow-to-deep)
- **Routing Margin Skew**: `p50 = 0.0404`
- **Head 1 (`taper_fast_red`)**: **`-63.1%` cold misses** (`98.60%` hit rate) at **`KL = 0.0037`**, **`Top-1 = 97.3%`**, **`Top-5 = 100.0%`**, **`PPL = -0.73%`**
- **Head 2 v2 (`DirectLogitRes`)**: `+9.56%` F1 jump across GDP attention-to-MoE boundaries (`L14 -> L15`)

Copy the resulting `benchmarks/results/m5pro/*.json` and `artifacts/generalization/*_m5pro_*.json` back to M2 Ultra to populate **Table 5 (Cross-Hardware Generalization: M2 Ultra 192 GB vs. M5 Pro 64 GB)** in the `LuckyRoute` manuscript.
