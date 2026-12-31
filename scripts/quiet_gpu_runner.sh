#!/usr/bin/env bash
# Quiet-window darkbloom-safe GPU benchmark runner for LuckyRoute (M2 Ultra 192 GB).
#
# Guarantees:
#   1. Checks live darkbloom 15-minute order cadence before pausing (refuses to run
#      during peak unless --force is passed).
#   2. Unloads watchdog FIRST, then stops darkbloom provider cleanly so no GPU memory
#      conflict occurs with 192 GB DeepSeek-V4.1 benchmarks.
#   3. Registers an unconditional EXIT/INT/TERM trap that terminates any lingering
#      benchmark server (port 18010/18011), reloads BOTH io.darkbloom.provider and
#      io.darkbloom.watchdog, and verifies `darkbloom status` before exiting.
#
# Usage:
#   ./scripts/quiet_gpu_runner.sh [--force] [--max-15m-orders 15] -- <command...>

set -euo pipefail

FORCE=0
MAX_15M_ORDERS=15
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    --max-15m-orders) MAX_15M_ORDERS="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [--force] [--max-15m-orders N] -- <benchmark command...>" >&2
  exit 2
fi

WATCHDOG_PLIST="$HOME/Library/LaunchAgents/io.darkbloom.watchdog.plist"
PROVIDER_PLIST="$HOME/Library/LaunchAgents/io.darkbloom.provider.plist"
PROVIDER_LOG="$HOME/.darkbloom/provider.log"

check_recent_orders() {
  python3 - "$PROVIDER_LOG" <<'PY'
import re, sys
from datetime import datetime, timezone
log_path = sys.argv[1]
now = datetime.now(timezone.utc)
cnt_15m = 0
cnt_60m = 0
ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4})")
try:
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 4_000_000))
        data = f.read().decode("utf-8", errors="replace")
    for line in data.splitlines():
        if "request.prep" not in line:
            continue
        m = ts_re.match(line)
        if not m:
            continue
        dt = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc)
        age_s = (now - dt).total_seconds()
        if 0 <= age_s <= 900:
            cnt_15m += 1
        if 0 <= age_s <= 3600:
            cnt_60m += 1
except FileNotFoundError:
    pass
print(f"{cnt_15m} {cnt_60m}")
PY
}

read -r ORDERS_15M ORDERS_60M < <(check_recent_orders)
echo "[quiet_gpu_runner] Current time: $(date) | Darkbloom orders: last 15m=${ORDERS_15M}, last 60m=${ORDERS_60M} (limit=${MAX_15M_ORDERS})"

if [[ "$FORCE" -eq 0 && "$ORDERS_15M" -gt "$MAX_15M_ORDERS" ]]; then
  echo "[quiet_gpu_runner] ABORT: Darkbloom traffic is elevated (${ORDERS_15M} > ${MAX_15M_ORDERS} in 15m). Keeping darkbloom online!" >&2
  exit 10
fi

# Only clean up ports reserved for this run. Do not pause the provider
# while another user or benchmark owns either endpoint.
if command -v lsof >/dev/null && lsof -nP -iTCP:18010-18011 -sTCP:LISTEN >/dev/null; then
  echo "[quiet_gpu_runner] ABORT: a reserved benchmark port is already occupied" >&2
  exit 11
fi
PAUSED_DARKBLOOM=0

wait_for_provider() {
  local last
  # LaunchAgents may have a live process for a minute before the IPC
  # endpoint is ready. Restarting during this window can interrupt warmup.
  for _ in $(seq 1 24); do
    last=$(darkbloom status 2>&1 || true)
    if [[ "$last" == *"Daemon: running"* ]] && launchctl list io.darkbloom.watchdog >/dev/null 2>&1; then
      echo "$last" | grep -E "Daemon|Model switch|Warm|Live load" || true
      return 0
    fi
    sleep 3
  done
  return 1
}

restore_darkbloom() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM
  echo ""
  echo "[quiet_gpu_runner] Cleanup trap triggered (rc=${rc}) at $(date)"
  # Ensure no stray benchmark omlx/llama-server processes hold GPU RAM
  for pid in $(lsof -nP -t -iTCP:18010-18011 -sTCP:LISTEN 2>/dev/null || true); do
    if ps -p "$pid" -o command= | grep -Eq '(omlx|llama-server).*--port 1801[01]([[:space:]]|$)'; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  sleep 2
  if [[ "$PAUSED_DARKBLOOM" -eq 1 ]]; then
    echo "[quiet_gpu_runner] Restoring io.darkbloom.provider and io.darkbloom.watchdog..."
    launchctl load "$PROVIDER_PLIST" 2>/dev/null || true
    sleep 3
    launchctl load "$WATCHDOG_PLIST" 2>/dev/null || true
    echo "[quiet_gpu_runner] Post-restore darkbloom status:"
    if ! wait_for_provider; then
      launchctl load "$WATCHDOG_PLIST" 2>/dev/null || true
      if ! launchctl list io.darkbloom.provider >/dev/null 2>&1; then
        darkbloom restart >/dev/null 2>&1 || true
      fi
      if ! wait_for_provider; then
        echo "[quiet_gpu_runner] ERROR: provider or watchdog still not ready" >&2
        if [[ "$rc" == 0 ]]; then rc=12; fi
      fi
    fi
  fi
  exit "$rc"
}
trap restore_darkbloom EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[quiet_gpu_runner] Unloading io.darkbloom.watchdog and io.darkbloom.provider..."
PAUSED_DARKBLOOM=1
launchctl unload "$WATCHDOG_PLIST" 2>/dev/null || true
sleep 1
launchctl unload "$PROVIDER_PLIST" 2>/dev/null || true

# Wait up to 45s for provider process to exit cleanly
for _ in $(seq 1 45); do
  if ! pgrep -f "darkbloom start" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if pgrep -f "darkbloom start" >/dev/null 2>&1; then
  echo "[quiet_gpu_runner] ABORT: provider has not stopped after 45s" >&2
  exit 13
fi

echo "[quiet_gpu_runner] Darkbloom cleanly paused. Launching GPU benchmark:"
echo "  $*"
# Child-only default protects shared hot-expert manifest on engines that honor it.
LUCKYROUTE_QUIET_GPU=1 OMLX_V41_HOT_SAVE="${OMLX_V41_HOT_SAVE:-0}" "$@"
echo "[quiet_gpu_runner] Benchmark completed cleanly at $(date)."
