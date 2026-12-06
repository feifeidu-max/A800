#!/usr/bin/env bash
set -u

ROOT="/duqifei/duqifei/fewshot"
TAG="${1:-route13_p0_lowquery_even_b12_seeds_20260529_31_20260528}"
LOG_ROOT="${ROOT}/logs/offline_router_analysis/route13_p0_lowquery_even_b12_20260528"
PID_DIR="${LOG_ROOT}/pids_${TAG}"
SUP_LOG="${LOG_ROOT}/supervisor_${TAG}.out"
DONE_MARK="${LOG_ROOT}/done_${TAG}.status"
DIAG_DIR="${ROOT}/logs/offline_router_analysis/label_free_router_diag_lowquery_even_b12"
RUN_DIAG="${ROOT}/scripts/run_label_free_router_diag_lowquery_gpu67_20260527.sh"
APPLY="${ROOT}/scripts/apply_label_free_router_from_diag_dir_20260527.py"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"

mkdir -p "${LOG_ROOT}" "${PID_DIR}"
: > "${SUP_LOG}"
rm -f "${DONE_MARK}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${SUP_LOG}"
}

run_seed() {
  local seed="$1"
  local diag_tag="label_free_router_lowquery_even_b12_seed${seed}_20260528"
  local out_tag="${diag_tag}"

  log "P0-A start seed=${seed} diag_tag=${diag_tag}"
  bash "${RUN_DIAG}" "${diag_tag}" 12 even "${seed}" >> "${SUP_LOG}" 2>&1
  local rc=$?
  log "P0-A diag finished seed=${seed} rc=${rc}"
  if [[ "${rc}" -ne 0 ]]; then
    return "${rc}"
  fi

  log "P0-A apply router seed=${seed}"
  "${PY}" "${APPLY}" \
    --diag-dir "${DIAG_DIR}" \
    --diag-tag "${diag_tag}" \
    --out-tag "${out_tag}" >> "${SUP_LOG}" 2>&1
  rc=$?
  log "P0-A apply finished seed=${seed} rc=${rc}"
  return "${rc}"
}

main() {
  local rc=0
  log "route13 P0 low-query stability audit start tag=${TAG}"
  log "seeds=20260529,20260530,20260531 max_val_batches=12 val_sample_mode=even"
  log "GPU policy: inner diagnostic script uses GPU6/GPU7 mixed ScanNet200+ScanNet++ queues."

  for seed in 20260529 20260530 20260531; do
    run_seed "${seed}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      log "stop after failed seed=${seed} rc=${rc}"
      echo "${rc}" > "${DONE_MARK}"
      return "${rc}"
    fi
  done

  echo "0" > "${DONE_MARK}"
  log "route13 P0 low-query stability audit done rc=0 done=${DONE_MARK}"
  return 0
}

main
