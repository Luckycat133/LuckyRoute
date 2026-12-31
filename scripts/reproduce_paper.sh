#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: scripts/reproduce_paper.sh [--cpu-only | --live-gpu | --help]

Modes:
  --cpu-only   Run fail-closed CPU-only reproducibility checks in an isolated temp dir:
               1. Focused pytest (-m "not gpu") across reproducibility & verification suites
               2. Audit archived results and pricing arithmetic
               3. Recompute CPU certificates, placement, quality and serving summaries and check tables
               4. LaTeX compilation check with tectonic (if installed)
               LUCKYROUTE_REPLAY_JOBS sets parallel report workers (default 1).
  --live-gpu   Print safe guidance for live GPU/MLX benchmarks (does not run GPU code).
  --help       Show this help message.
EOF
}

run_live_gpu_help() {
  cat <<'EOF'
Live GPU / MLX reproduction is intentionally not executed by this script.
To run full-model GPU / MLX benchmarks safely on Apple Silicon:
  1. Ensure no competing GPU/MLX jobs are running and verify unified memory headroom.
  2. Always launch via scripts/quiet_gpu_runner.sh (never run full-model GPU directly).
  3. Use a fresh result path. For the paired decode schedule run
       bash scripts/quiet_gpu_runner.sh -- python3 scripts/bench_routing_state.py --live --out fresh.json
  4. For instructions on the remaining studies see docs/paper/CAMERA_READY_CHECKLIST.md.
EOF
}

compare_json_files() {
  local actual_path="$1"
  local expected_path="$2"
  local ignore_keys="$3"
  local tol="${4:-1e-8}"

  "${PYTHON_BIN}" -I scripts/cpu_reports.py compare \
    "${actual_path}" "${expected_path}" "${ignore_keys}" "${tol}"
}

compile_tex_check() {
  local tex_path="$1"
  local out_dir="$2"
  local log_path="${out_dir}/$(basename "${tex_path%.tex}.log")"

  if [[ ! -f "${tex_path}" ]]; then
    echo "Missing TeX source: ${tex_path}" >&2
    return 1
  fi

  mkdir -p "${out_dir}"
  if ! tectonic --keep-logs --outdir "${out_dir}" "${tex_path}" >"${out_dir}/tectonic.out" 2>&1; then
    cat "${out_dir}/tectonic.out" >&2
    return 1
  fi
  test -s "${log_path}" && test -s "${log_path%.log}.pdf" || return 1
  if grep -Ei 'undefined (references|citations|control sequence)|Warning: (Citation|Reference).*undefined|Missing character|multiply defined|Overfull .[hv]box' "${log_path}"; then
    echo "TeX warnings in ${log_path}" >&2
    return 1
  fi
}

run_cpu_only() {
  cd "${REPO_ROOT}"
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/luckyroute_repro.XXXXXX")"
  trap 'rm -rf "${tmp_dir}"' EXIT

  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

  echo "[1/4] Running focused CPU pytest suites..."
  "${PYTHON_BIN}" -m pytest -q -m "not gpu" \
    tests/test_cpu_reports.py tests/test_reproducibility_artifacts.py \
    tests/test_audit_paper_results.py \
    tests/test_audit_allocation.py \
    tests/test_mass_runtime.py \
    tests/test_verification_quality.py \
    tests/test_block_placement.py \
    tests/test_joint_dp.py \
    tests/test_mass_guard.py tests/test_paid_curve.py \
    tests/test_policy_controller.py \
    tests/test_summarize_verification.py \
    tests/test_verification.py \
    tests/test_online_cover.py \
    tests/test_{online_statistics,online_luckyroute,capacity_step,box_precision,layer_observations,controller_note}.py \
    tests/test_{cut_graph,staging_certificate,quality_adapter,quality_legacy}.py \
    tests/test_{logical_routing,paid_guard,uniform_reuse,cache_reference}.py \
    tests/test_{mixture_oracle,verification_oracle,subset_guard,subset_priority}.py \
    tests/test_{tie_transfer,placement_transfer,transfer_stress,screened_policy}.py \
    tests/test_{routing_state,match_verification,score_numeric,calibrate_numeric}.py \
    tests/test_{counterbalanced,budget,bench_code,code_judge,code_checks,task_rates,score_sensitivity,bench_dispatch,suffix_quality}.py \
    tests/test_{ranked_runtime,ranked_serving,rank_positions,ranked_identity,entry_runtime,entry_serving,entry_replay,startup_runtime,startup_serving,renewal_serving,victim_order,rent_guard,replay_rent}.py \
    tests/test_{filler_exchange,substitute_quality}.py \
    tests/test_{return_schedule,savings_bound,layer_quota,rejection_audit,epoch_metal,epoch_verification,epoch_cache}.py \
    tests/test_{epoch_runtime,partition_effects,partition_tasks,cache_restore,strict_cache,marked_cache}.py \
    tests/test_{pin_runtime,physical_trace,pin_serving,forecast_runtime,forecast_serving,eviction_duration,interval_guard,eviction_forecast,eviction_intervals,eviction_controls,prior_runtime,serving_start}.py \
    tests/test_{rolling_reuse,rolling_quality,pin_reuse,pin_curve,pin_priority,recovery_records,replacement_tables}.py \
    tests/test_priced_{reuse,quality}.py \
    tests/test_{finite_price,continuation_price,continuous_game,advice_guard}.py \
    tests/test_{paired_price,pricing_note}.py \
    tests/test_{mass_rounding,mass_advice,rounding_quality,advice_metal}.py \
    tests/test_{mixture_projection,projection_quality}.py \
    tests/test_{capped_rounding,capped_replay}.py \
    tests/test_{family_routing,family_quality}.py \
    tests/test_{prefetch_budget,lookahead_quality,forecast_table}.py \
    tests/test_{deterministic_cache,prefix_history,committed_routing,tree_history,tree_path,unified_scenarios,block_cache,history_quality}.py \
    tests/test_{summarize_quality,summarize_numeric,summarize_routing_state,transfer_quality,staging_score,staging_quality,summarize_staging}.py \
    tests/test_{staging_oracle,staging_pacing,staging_layers,audit_staging}.py \
    tests/test_{staging_utility,replay_staging_utility,replay_staging_cross,staging_guard,staging_guard_layers,staging_admission,audit_staging_transfer}.py \
    tests/test_check_serving_runtime.py

  echo "[2/4] Running paper audit and pricing table checks..."
  "${PYTHON_BIN}" scripts/audit_paper_results.py --check
  "${PYTHON_BIN}" scripts/verify_pricing_table.py
  "${PYTHON_BIN}" scripts/audit_unified_scenarios.py

  echo "[3/4] Running reproducible CPU artifact comparisons in isolated temp dir..."
  local gamma_tmp="${tmp_dir}/gamma_bootstrap_ci.json"
  "${PYTHON_BIN}" scripts/compute_gamma_bootstrap.py \
    --report artifacts/pareto_report.json \
    --out "${gamma_tmp}"
  compare_json_files "${gamma_tmp}" "benchmarks/results/gamma_bootstrap_ci.json" "source_report" "1e-8"

  local policy_tmp="${tmp_dir}/verification_policy.json"
  "${PYTHON_BIN}" scripts/bench_verification.py \
    --calibrate \
    --profile "${policy_tmp}"
  compare_json_files "${policy_tmp}" "artifacts/verification_policy.json" "" "1e-8"

  "${PYTHON_BIN}" scripts/audit_allocation.py --out "${tmp_dir}/audit.json"
  compare_json_files "${tmp_dir}/audit.json" "benchmarks/results/allocation_audit.json" ""
  local placement_tmp="${tmp_dir}/block_placement.json"
  "${PYTHON_BIN}" scripts/replay_block_placement.py \
    --counts artifacts/placement_counts.npz \
    --output "${placement_tmp}"
  compare_json_files "${placement_tmp}" "benchmarks/results/block_placement.json" "" "1e-8"

  "${PYTHON_BIN}" scripts/replay_block_placement.py \
    --counts artifacts/placement_counts.npz --slots-per-layer 176 --quantum 8 \
    --minimum 112 --maximum 344 --output "${tmp_dir}/block_placement_7040.json"
  compare_json_files "${tmp_dir}/block_placement_7040.json" "benchmarks/results/block_placement_7040.json" ""
  "${PYTHON_BIN}" scripts/check_recovery_records.py
  "${PYTHON_BIN}" scripts/replay_eviction_duration.py --fit --out "${tmp_dir}/eviction_duration_fit.json"
  compare_json_files "${tmp_dir}/eviction_duration_fit.json" artifacts/eviction_duration.json ""
  "${PYTHON_BIN}" -I scripts/cpu_reports.py replay "${tmp_dir}"
  "${PYTHON_BIN}" scripts/paper_evidence.py --check
  "${PYTHON_BIN}" scripts/verify_replacement_tables.py --check

  echo "[4/4] Checking tectonic LaTeX build..."
  if command -v tectonic >/dev/null 2>&1; then
    compile_tex_check "docs/paper/luckyroute_paper.tex" "${tmp_dir}/paper"
    compile_tex_check "docs/paper/luckyroute_supplement.tex" "${tmp_dir}/supplement"
    compile_tex_check "docs/paper/strict_restoration.tex" "${tmp_dir}/restoration"
    compile_tex_check "docs/paper/credit_capacity.tex" "${tmp_dir}/capacity"
    compile_tex_check "docs/paper/online_pricing.tex" "${tmp_dir}/pricing"
    compile_tex_check "docs/paper/online_controller.tex" "${tmp_dir}/controller"
  else
    echo "tectonic not installed; skipping LaTeX compile."
  fi
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

case "$1" in
  --cpu-only)
    run_cpu_only
    ;;
  --live-gpu)
    run_live_gpu_help
    ;;
  --help|-h)
    usage
    ;;
  *)
    echo "Unknown option: $1" >&2
    usage
    exit 1
    ;;
esac
