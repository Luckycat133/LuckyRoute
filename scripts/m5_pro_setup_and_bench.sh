#!/usr/bin/env bash
# LuckyRoute M5 Pro 64 GB Mac mini One-Click Setup & Paired Offload Benchmark
# Target model: mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (54.46 GiB)
# Requires: Apple Silicon M5 Pro 64 GB, oMLX >= v0.8.9 (native NemoChonk offload #6717 + NAX GDP #6776)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DEFAULT_MODEL_ROOT="$HOME/omlx-models"
if [[ -d "/Volumes/ACSIS/Model Library/hf" ]]; then
  DEFAULT_MODEL_ROOT="/Volumes/ACSIS/Model Library/hf"
fi
MODEL_REPO="mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
MODEL_DIR="${MODEL_DIR:-${DEFAULT_MODEL_ROOT}/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp}"
QWEN_MODEL_REPO="${QWEN_MODEL_REPO:-mlx-community/Qwen4-35B-A3B-oQ4e-mtp}"
QWEN_MODEL_DIR="${QWEN_MODEL_DIR:-${DEFAULT_MODEL_ROOT}/Qwen4-35B-A3B-oQ4e-mtp}"
RESIDENT_FRACTION="${RESIDENT_FRACTION:-}"
NANO_RESIDENT_FRACTION="${NANO_RESIDENT_FRACTION:-${RESIDENT_FRACTION:-0.48}}"
QWEN_RESIDENT_FRACTION="${QWEN_RESIDENT_FRACTION:-${RESIDENT_FRACTION:-0.72}}"
HOTROUTE_PROFILE="${HOTROUTE_PROFILE:-lucky_pareto}"
PORT="${PORT:-18020}"
MODE="${1:-check}"

OMLX_BIN="${OMLX_BIN:-}"
if [[ -z "${OMLX_BIN}" ]]; then
  if [[ -x "$HOME/omlx-m5pro-venv/bin/omlx" ]]; then
    OMLX_BIN="$HOME/omlx-m5pro-venv/bin/omlx"
  elif [[ -x "/Users/jack/omlx-m5pro-venv/bin/omlx" ]]; then
    OMLX_BIN="/Users/jack/omlx-m5pro-venv/bin/omlx"
  else
    OMLX_BIN="$(command -v omlx 2>/dev/null || echo omlx)"
  fi
fi

echo "=== LuckyRoute M5 Pro 64 GB Hardware & Software Check ==="
HW_MODEL="$(sysctl -n hw.model 2>/dev/null || echo unknown)"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB=$(( MEM_BYTES / 1073741824 ))
WIRED_MB="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)"
OMLX_VER="$("${OMLX_BIN}" --version 2>/dev/null || echo missing)"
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
  echo "  5) Run full setup + generalize + live-ab one-command pipeline:"
  echo "     $0 all"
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

OMLX_PY="${OMLX_PY:-}"
if [[ -z "${OMLX_PY}" ]]; then
  if [[ -x "$HOME/omlx-m5pro-venv/bin/python3" ]]; then
    OMLX_PY="$HOME/omlx-m5pro-venv/bin/python3"
  elif [[ -x "/opt/homebrew/opt/omlx/libexec/bin/python" ]]; then
    OMLX_PY="/opt/homebrew/opt/omlx/libexec/bin/python"
  else
    OMLX_PY="$(command -v python3)"
  fi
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

run_live_ab_for_model() {
  local label="$1"
  local m_dir="$2"
  local out_dir="$3"
  local bundle_json="$4"
  local res_frac="$5"
  local m_parent m_name log_file srv_pid ready baseline_json lucky_json base_dir head2_path

  if [[ ! -f "${m_dir}/config.json" ]]; then
    echo "WARN: Model not found at ${m_dir}; skipping ${label} live-ab." >&2
    return 1
  fi

  if [[ "${label}" == "nemochonk_nano_95b" && "${WIRED_MB}" -eq 0 ]]; then
    if awk "BEGIN {exit !(${res_frac} > 0.58)}"; then
      echo "WARN: NemoChonk-Nano-95B r=${res_frac} exceeds safe default 48 GiB wired cap (<=0.58); raise via 'sudo sysctl iogpu.wired_limit_mb=57344' or lower NANO_RESIDENT_FRACTION." >&2
    fi
  fi

  m_parent="$(dirname "${m_dir}")"
  m_name="$(basename "${m_dir}")"
  baseline_json="${out_dir}/${label}_baseline_live.json"
  lucky_json="${out_dir}/${label}_luckyroute_live.json"
  base_dir="${out_dir}/_omlx_base_${label}"
  head2_path="$(dirname "${bundle_json}")/head2.safetensors"
  mkdir -p "${base_dir}"
  cat > "${base_dir}/model_settings.json" <<EOF
{
  "version": 4,
  "models": {
    "${m_name}": {
      "moe_expert_offload_enabled": true,
      "moe_expert_offload_resident_fraction": ${res_frac},
      "mtp_enabled": true,
      "is_pinned": true
    }
  }
}
EOF

  echo "=== [${label}] Launching pristine oMLX serve (Baseline, r=${res_frac}, HotRoute OFF) on :${PORT} ==="
  log_file="${out_dir}/omlx_m5pro_${label}_baseline.log"
  env -u OMLX_STEER_PROFILES -u OMLX_HOTROUTE_PROFILE -u OMLX_HOTROUTE_PROFILES_JSON -u OMLX_HOTROUTE_HEAD2_WEIGHTS \
    "${OMLX_BIN}" serve --model-dir "${m_parent}" --base-path "${base_dir}" --host 127.0.0.1 --port "${PORT}" > "${log_file}" 2>&1 &
  srv_pid=$!

  ready=0
  for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" | grep -q "${m_name}"; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "ERROR: oMLX failed to serve ${m_name} (baseline). Tail of ${log_file}:" >&2
    tail -n 40 "${log_file}" >&2
    kill -TERM "${srv_pid}" 2>/dev/null || true
    wait "${srv_pid}" 2>/dev/null || true
    return 1
  fi

  "${OMLX_PY}" - "${PORT}" "${m_name}" "${baseline_json}" "${label}_baseline" <<'PY'
import json, sys, time, urllib.request
port, model_id, out_path, tag = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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
    print(f"  [{tag}] {name:14s}: {tps:5.1f} tok/s ({ct} tok in {dt:.2f}s)", flush=True)
with open(out_path, "w") as f:
    json.dump({"model_id": model_id, "arm": tag, "runs": rows}, f, indent=2)
PY

  kill -TERM "${srv_pid}" 2>/dev/null || true
  wait "${srv_pid}" 2>/dev/null || true

  echo "=== [${label}] Launching oMLX serve (LuckyRoute ON: ${HOTROUTE_PROFILE}, r=${res_frac}, bundle=$(basename "$(dirname "${bundle_json}")")) on :${PORT} ==="
  log_file="${out_dir}/omlx_m5pro_${label}_luckyroute.log"
  if [[ -f "${head2_path}" ]]; then
    OMLX_HOTROUTE_REPO="${REPO_DIR}" \
    OMLX_HOTROUTE_PROFILE="${HOTROUTE_PROFILE}" \
    OMLX_HOTROUTE_PROFILES_JSON="${bundle_json}" \
    OMLX_HOTROUTE_HEAD2_WEIGHTS="${head2_path}" \
      "${OMLX_BIN}" serve --model-dir "${m_parent}" --base-path "${base_dir}" --host 127.0.0.1 --port "${PORT}" > "${log_file}" 2>&1 &
  else
    OMLX_HOTROUTE_REPO="${REPO_DIR}" \
    OMLX_HOTROUTE_PROFILE="${HOTROUTE_PROFILE}" \
    OMLX_HOTROUTE_PROFILES_JSON="${bundle_json}" \
      "${OMLX_BIN}" serve --model-dir "${m_parent}" --base-path "${base_dir}" --host 127.0.0.1 --port "${PORT}" > "${log_file}" 2>&1 &
  fi
  srv_pid=$!

  ready=0
  for _ in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" | grep -q "${m_name}"; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "ERROR: oMLX failed to serve ${m_name} (LuckyRoute ON). Tail of ${log_file}:" >&2
    tail -n 40 "${log_file}" >&2
    kill -TERM "${srv_pid}" 2>/dev/null || true
    wait "${srv_pid}" 2>/dev/null || true
    return 1
  fi

  "${OMLX_PY}" - "${PORT}" "${m_name}" "${lucky_json}" "${label}_luckyroute" <<'PY'
import json, sys, time, urllib.request
port, model_id, out_path, tag = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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
    print(f"  [{tag}] {name:14s}: {tps:5.1f} tok/s ({ct} tok in {dt:.2f}s)", flush=True)
with open(out_path, "w") as f:
    json.dump({"model_id": model_id, "arm": tag, "runs": rows}, f, indent=2)
PY

  kill -TERM "${srv_pid}" 2>/dev/null || true
  wait "${srv_pid}" 2>/dev/null || true
}

if [[ "${MODE}" == "live-ab" ]]; then
  OUT_DIR="${REPO_DIR}/benchmarks/results/m5pro"
  SUMMARY_JSON="${REPO_DIR}/benchmarks/results/m5_pro_64g_live_ab.json"
  mkdir -p "${OUT_DIR}" "$(dirname "${SUMMARY_JSON}")"

  NANO_TAG="r48"
  if [[ "${NANO_RESIDENT_FRACTION}" == "0.72" ]]; then
    NANO_TAG="r72"
  fi
  NANO_BUNDLE="${REPO_DIR}/artifacts/bundles/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_${NANO_TAG}/profiles.json"
  QWEN_BUNDLE="${REPO_DIR}/artifacts/bundles/Qwen4-35B-A3B-oQ4e-mtp_r48/profiles.json"

  RAN_NANO=0
  RAN_QWEN=0
  if run_live_ab_for_model "nemochonk_nano_95b" "${MODEL_DIR}" "${OUT_DIR}" "${NANO_BUNDLE}" "${NANO_RESIDENT_FRACTION}"; then
    RAN_NANO=1
  fi
  if run_live_ab_for_model "qwen4_35b" "${QWEN_MODEL_DIR}" "${OUT_DIR}" "${QWEN_BUNDLE}" "${QWEN_RESIDENT_FRACTION}"; then
    RAN_QWEN=1
  fi

  "${OMLX_PY}" - "${OUT_DIR}" "${SUMMARY_JSON}" "${RAN_NANO}" "${RAN_QWEN}" "${NANO_RESIDENT_FRACTION}" "${QWEN_RESIDENT_FRACTION}" <<'PY'
import json, os, sys
out_dir, summary_path, ran_nano, ran_qwen = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
res_fracs = {"nemochonk_nano_95b": float(sys.argv[5]), "qwen4_35b": float(sys.argv[6])}

def load_arm(label, arm):
    p = os.path.join(out_dir, f"{label}_{arm}_live.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

summary = {
    "hardware_profile": "m5_pro_64gb",
    "models": {},
}
for label, ran in [("nemochonk_nano_95b", ran_nano), ("qwen4_35b", ran_qwen)]:
    base = load_arm(label, "baseline")
    lucky = load_arm(label, "luckyroute")
    entry = {
        "available": bool(base and lucky),
        "resident_fraction": res_fracs[label],
        "baseline": base,
        "luckyroute": lucky,
        "paired_speedup": [],
    }
    if base and lucky:
        b_map = {r["name"]: r["client_tps"] for r in base.get("runs", [])}
        for r in lucky.get("runs", []):
            b_tps = b_map.get(r["name"])
            speedup = round(r["client_tps"] / b_tps, 3) if (b_tps and b_tps > 0) else None
            entry["paired_speedup"].append({"name": r["name"], "baseline_tps": b_tps, "luckyroute_tps": r["client_tps"], "speedup": speedup})
    summary["models"][label] = entry

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Wrote paired A/B summary to {summary_path}")
PY
  echo "=== Done! Inspect server MoE/MTP telemetry in ${OUT_DIR} ==="
  grep -E "MTP\[|MoE offload:|Chat completion:" "$HOME/.omlx/logs/server.log" 2>/dev/null | tail -n 20 || true
  exit 0
fi

if [[ "${MODE}" == "all" ]]; then
  "$0" download
  "$0" generalize
  "$0" live-ab
  exit 0
fi

echo "Unknown mode: ${MODE} (expected: check | download | generalize | live-ab | all)" >&2
exit 2
