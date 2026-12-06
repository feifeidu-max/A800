#!/usr/bin/env bash
set -u

TAG="${1:-label_free_router_diag_lowquery_gpu67_20260527_run1}"
MAX_BATCHES="${2:-10}"
VAL_SAMPLE_MODE="${3:-first}"
DIAG_SEED="${4:-20260527}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_router_label_free.py"
LOG_DIR="${ROOT}/logs/offline_router_analysis/label_free_router_diag_lowquery_${VAL_SAMPLE_MODE}_b${MAX_BATCHES}"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

: > "${SUMMARY}"
: > "${SUP_LOG}"
rm -f "${DONE_MARK}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${SUP_LOG}"
}

run_one() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local stem="${dataset}_k5_rcpl_cqg_v3_base_singleton_guard_${split}_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
  local config="exp/${dataset}/${stem}/config.py"
  local weight="exp/${dataset}/${stem}/model/${split}_model_last.pth"
  local out_json="${LOG_DIR}/${dataset}_${split}_${TAG}.label_free_diag.json"
  local out_log="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.label_free_diag.out"

  if [[ ! -f "${config}" || ! -f "${weight}" ]]; then
    echo "${dataset} ${split} missing config_or_weight config=${config} weight=${weight}" >> "${SUMMARY}"
    return 1
  fi

  log "diag launch dataset=${dataset} split=${split} gpu=${gpu} max_val_batches=${MAX_BATCHES} val_sample_mode=${VAL_SAMPLE_MODE} seed=${DIAG_SEED}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${DIAG}" \
    --config-file "${config}" \
    --weight "${weight}" \
    --output "${out_json}" \
    --regis-key "${split}" \
    --max-val-batches "${MAX_BATCHES}" \
    --val-sample-mode "${VAL_SAMPLE_MODE}" \
    --num-worker 4 \
    --device cuda \
    --seed "${DIAG_SEED}" \
    > "${out_log}" 2>&1
  local rc=$?
  log "diag finish dataset=${dataset} split=${split} gpu=${gpu} rc=${rc}"
  echo "${dataset} ${split} rc=${rc} json=${out_json} log=${out_log}" >> "${SUMMARY}"
  return "${rc}"
}

run_queue() {
  local gpu="$1"
  shift
  local pairs=("$@")
  local rc=0
  for pair in "${pairs[@]}"; do
    local dataset="${pair%%:*}"
    local split="${pair##*:}"
    run_one "${dataset}" "${split}" "${gpu}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      return "${rc}"
    fi
  done
  return 0
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; seeded label-free low-query router diagnostics; max_val_batches=${MAX_BATCHES}; val_sample_mode=${VAL_SAMPLE_MODE}; seed=${DIAG_SEED}; eval-only"

(
  run_queue 6 \
    scannet200:regis1 scannetpp:regis1 \
    scannet200:regis3 scannetpp:regis3 \
    scannet200:regis5 scannetpp:regis5
) &
pid6=$!
echo "${pid6}" > "${PID_DIR}/gpu6_mixed_diag.pid"

(
  run_queue 7 \
    scannet200:regis2 scannetpp:regis2 \
    scannet200:regis4 scannetpp:regis4
) &
pid7=$!
echo "${pid7}" > "${PID_DIR}/gpu7_mixed_diag.pid"

rc=0
wait "${pid6}" || rc=$?
wait "${pid7}" || rc=$?

finish_with_status "${rc}"
