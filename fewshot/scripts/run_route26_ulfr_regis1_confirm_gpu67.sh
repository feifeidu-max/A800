#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/duqifei/duqifei/fewshot}"
REPO="${REPO:-${ROOT}/gfs-vl-rcpl-incremental-exp}"
PY="${PY:-/duqifei/duqifei/.conda/envs/pointcept/bin/python}"
TAG="${1:-route26_ulfr_regis1_confirm_$(date +%Y%m%d_%H%M%S)}"
MODE="${MODE:-full}"
MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-12}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/route26_ulfr_confirm/${TAG}}"
PID_DIR="${LOG_DIR}/pids_${TAG}"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${REPO}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if [[ "${MODE}" == "smoke" ]]; then
  MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-1}"
fi

echo "${TAG}" > "${LOG_DIR}/tag.txt"
echo "${MODE}" > "${LOG_DIR}/mode.txt"
echo "$$" > "${PID_DIR}/supervisor.pid"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/supervisor_${TAG}.out"
}

task() {
  local name="$1"
  local gpu="$2"
  shift 2
  local out="${LOG_DIR}/${name}_${TAG}.out"
  log "launch ${name} on GPU${gpu}: $*"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTHONUNBUFFERED=1
    "$@"
  ) >"${out}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${PID_DIR}/${name}.pid"
}

K1_200_FILTER=()
K1_PP_FILTER=()
if [[ "${MODE}" == "smoke" ]]; then
  K1_200_FILTER=(--candidate expand125_bgcap2)
  K1_PP_FILTER=(--candidate expand1375_bgcap2)
fi

log "start Route26 ULFR regis1 confirmation; mode=${MODE}; max_val_batches=${MAX_VAL_BATCHES}"
log "python=${PY}"
log "GPU mapping: GPU6=k1_scannet200+k5_scannetpp, GPU7=k1_scannetpp+k5_scannet200"

task k1_scannet200 6 "${PY}" scripts/route23_family_diag.py \
  --dataset scannet200 \
  --max-val-batches "${MAX_VAL_BATCHES}" \
  --output-dir "${LOG_DIR}/k1_scannet200" \
  "${K1_200_FILTER[@]}"

task k5_scannetpp 6 "${PY}" scripts/route26_k5_regis1_pair_diag.py \
  --dataset scannetpp \
  --max-val-batches "${MAX_VAL_BATCHES}" \
  --output-dir "${LOG_DIR}/k5_scannetpp"

task k1_scannetpp 7 "${PY}" scripts/route23_family_diag.py \
  --dataset scannetpp \
  --max-val-batches "${MAX_VAL_BATCHES}" \
  --output-dir "${LOG_DIR}/k1_scannetpp" \
  "${K1_PP_FILTER[@]}"

task k5_scannet200 7 "${PY}" scripts/route26_k5_regis1_pair_diag.py \
  --dataset scannet200 \
  --max-val-batches "${MAX_VAL_BATCHES}" \
  --output-dir "${LOG_DIR}/k5_scannet200"

load_seen=0
for _ in $(seq 1 60); do
  gpu_state="$(nvidia-smi --id=6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)"
  if echo "${gpu_state}" | awk -F, '{gsub(/ /,"",$2); gsub(/ /,"",$3); if (($2+0)>1024 || ($3+0)>5) found=1} END {exit found?0:1}'; then
    load_seen=1
    printf '%s\n%s\n' "$(date '+%F %T')" "${gpu_state}" > "${LOG_DIR}/gpu_load_seen_${TAG}.status"
    log "confirmed real GPU load"
    break
  fi
  sleep 2
done

if [[ "${load_seen}" -ne 1 ]]; then
  log "ERROR: no real GPU load observed after launch"
  echo 44 > "${LOG_DIR}/done_${TAG}.status"
  exit 44
fi

status=0
for pid_file in "${PID_DIR}"/k*.pid; do
  name="$(basename "${pid_file}" .pid)"
  pid="$(cat "${pid_file}")"
  if wait "${pid}"; then
    log "done ${name}"
  else
    rc=$?
    log "failed ${name} rc=${rc}"
    status="${rc}"
  fi
done

{
  echo "Route26 ULFR regis1 confirmation"
  echo "tag=${TAG}"
  echo "mode=${MODE}"
  echo "max_val_batches=${MAX_VAL_BATCHES}"
  echo "status=${status}"
  find "${LOG_DIR}" -maxdepth 3 -type f -name '*.csv' | sort
} > "${LOG_DIR}/summary_${TAG}.txt"

echo "${status}" > "${LOG_DIR}/done_${TAG}.status"
log "finish status=${status}"
exit "${status}"
