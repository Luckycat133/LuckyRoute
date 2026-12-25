#!/usr/bin/env bash
# LuckyRoute M5 Pro 64 GB Mac mini One-Click Setup & Paired Offload Benchmark
# Target model: mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (54.46 GiB)
# Requires: Apple Silicon M5 Pro 64 GB, oMLX >= v0.8.9 (native NemoChonk offload #6717 + NAX GDP #6776)
set -euo pipefail

MODEL_REPO="mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
MODEL_DIR="${MODEL_DIR:-$HOME/omlx-models/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp}"
REPO_DIR="${REPO_DIR:-$HOME/projects/LuckyRoute}"
PORT="${PORT:-18020}"
MODE="${1:-check}"

echo "=== LuckyRoute M5 Pro 64 GB Hardware & Software Check ==="
HW_MODEL="$(sysctl -n hw.model 2>/dev/null || echo unknown)"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB=$(( MEM_BYTES / 1073741824 ))
WIRED_MB="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)"
OMLX_VER="$(omlx --version 2>/dev/null || echo missing)"
echo "  hw.model             : ${HW_MODEL}"
echo "  hw.memsize           : ${MEM_GB} GiB"
echo "  iogpu.wired_limit_mb : ${WIRED_MB} MiB (0 = macOS default ~75% RAM)"
echo "  omlx --version       : ${OMLX_VER}"
echo "  model dir            : ${MODEL_DIR}"

if [[ "${MODE}" == "check" ]]; then
  echo ""
  echo "Next commands:"
  echo "  1) Install/upgrade oMLX >= 0.8.9 : brew upgrade omlx || brew install omlx"
  echo "  2) Download model (or rsync from M2 Ultra):"
  echo "     $0 download"
  echo "  3) Run low-RAM F_NOCACHE cross-arch characterization (r=0.65 & r=0.72):"
  echo "     $0 generalize"
  echo "  4) Run live paired oMLX SSD-offload benchmark (Baseline vs LuckyRoute):"
  echo "     $0 live-ab"
  echo "  Optional (raise GPU wired cap to 56 GiB for r=0.72 tier):"
  echo "     sudo sysctl iogpu.wired_limit_mb=57344"
  exit 0
fi

if [[ "${MODE}" == "download" ]]; then
  mkdir -p "$(dirname "${MODEL_DIR}")"
  if command -v hf >/dev/null 2>&1; then
    hf download "${MODEL_REPO}" --local-dir "${MODEL_DIR}"
  else
    huggingface-cli download "${MODEL_REPO}" --local-dir "${MODEL_DIR}"
  fi
  echo "=== Model ready at ${MODEL_DIR} ==="
  du -sh "${MODEL_DIR}"
  exit 0
fi

OMLX_PY="/opt/homebrew/opt/omlx/libexec/bin/python"
if [[ ! -x "${OMLX_PY}" ]]; then
  OMLX_PY="$(command -v python3)"
fi

if [[ "${MODE}" == "generalize" ]]; then
  if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "ERROR: Model not found at ${MODEL_DIR}. Run '$0 download' or rsync from M2 Ultra first." >&2
    exit 1
  fi
  cd "${REPO_DIR}"
  echo "=== [1/2] Running exact F_NOCACHE streaming generalize_eval at r=0.65 (default 48 GiB wired cap) ==="
  "${OMLX_PY}" -m luckyroute.generalize_eval \
    --model-dir "${MODEL_DIR}" \
    --resident-fraction 0.65 \
    --low-mem-stream \
    --out-suffix "_m5pro_r065"
  echo "=== [2/2] Running exact F_NOCACHE streaming generalize_eval at r=0.72 (56 GiB wired cap) ==="
  "${OMLX_PY}" -m luckyroute.generalize_eval \
    --model-dir "${MODEL_DIR}" \
    --resident-fraction 0.72 \
    --low-mem-stream \
    --out-suffix "_m5pro_r072"
  echo "=== Generalization JSONs saved under ${REPO_DIR}/artifacts/generalization/ ==="
  exit 0
fi

if [[ "${MODE}" == "live-ab" ]]; then
  if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "ERROR: Model not found at ${MODEL_DIR}." >&2
    exit 1
  fi
  OUT_DIR="${REPO_DIR}/benchmarks/results/m5pro"
  mkdir -p "${OUT_DIR}"
  MODEL_PARENT="$(dirname "${MODEL_DIR}")"
  MODEL_NAME="$(basename "${MODEL_DIR}")"
  echo "=== Launching pristine oMLX serve for ${MODEL_NAME} on :${PORT} ==="
  LOG_FILE="${OUT_DIR}/omlx_m5pro_baseline.log"
  omlx serve --model-dir "${MODEL_PARENT}" --host 127.0.0.1 --port "${PORT}" > "${LOG_FILE}" 2>&1 &
  SRV_PID=$!
  trap 'kill -TERM "${SRV_PID}" 2>/dev/null || true; wait "${SRV_PID}" 2>/dev/null || true' EXIT

  READY=0
  for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" | grep -q "${MODEL_NAME}"; then
      READY=1
      break
    fi
    sleep 2
  done
  if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: oMLX failed to serve ${MODEL_NAME}. Tail of ${LOG_FILE}:" >&2
    tail -n 40 "${LOG_FILE}" >&2
    exit 1
  fi

  "${OMLX_PY}" - "${PORT}" "${MODEL_NAME}" "${OUT_DIR}/m5pro_baseline_live.json" <<'PY'
import json, sys, time, urllib.request
port, model_id, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
prompts = [
    ("cold_start", "Write a clean Python Dijkstra shortest-path implementation with heap optimization and unit tests."),
    ("coding_warm_1", "Implement an O(1) LRU Cache in Python using a doubly linked list with get, put, and assertions."),
    ("coding_warm_2", "Write a Python B-Tree (order 3) search and insertion implementation with self-tests."),
    ("topic_zh", "请从统一内存和 NVMe 带宽角度，分析在 64GB Mac mini 上流式卸载运行 95B MoE 模型时的瓶颈与优化方向。"),
]
rows = []
for name, p in prompts:
    body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": p}], "temperature": 0.0, "max_tokens": 320}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = res.get("usage", {})
    ct = int(u.get("completion_tokens", 0))
    tps = round(ct / max(dt, 1e-6), 2)
    rows.append({"name": name, "wall_s": round(dt, 2), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": ct, "client_tps": tps})
    print(f"  [M5Pro Baseline] {name:14s}: {tps:5.1f} tok/s ({ct} tok in {dt:.2f}s)", flush=True)
with open(out_path, "w") as f:
    json.dump({"model_id": model_id, "runs": rows}, f, indent=2)
print(f"Saved {out_path}")
PY
  echo "=== Done! Inspect server MoE/MTP telemetry in ${LOG_FILE} ==="
  grep -E "MTP\[|MoE offload:|Chat completion:" "$HOME/.omlx/logs/server.log" 2>/dev/null | tail -n 20 || true
  exit 0
fi

echo "Unknown mode: ${MODE} (expected: check | download | generalize | live-ab)" >&2
exit 2
