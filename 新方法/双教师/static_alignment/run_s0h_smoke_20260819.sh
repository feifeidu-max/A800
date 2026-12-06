#!/usr/bin/env bash
# S0-H 1-epoch smoke launch: vanilla PS + HOP3D + AI-off, single GPU (0-2 project rule).
set -u
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/HOP3D"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
RUN_ID="${RUN_ID:-s0h_phase2_scannet200_k5_regis1_aioff_smoke_20260819}"
CFG_NAME="s0h_phase2_scannet200_k5_regis1_aioff_smoke_20260819"
EXP_NAME="${RUN_ID}"
CUDA_DEVICES="${CUDA_DEVICES:-1}"
LOG_DIR="${ROOT}/logs/${RUN_ID}"
LOG="${LOG_DIR}/${RUN_ID}.train.out"
PID_FILE="${LOG_DIR}/${RUN_ID}.pid"
DONE_PATH="${LOG_DIR}/done_${RUN_ID}.status"

mkdir -p "${LOG_DIR}"
if [[ -e "${PID_FILE}" || -e "${DONE_PATH}" ]]; then
  echo "Refusing to reuse existing run: ${RUN_ID}" >&2
  exit 2
fi

cd "${REPO}"
CMD="CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} sh scripts/train.sh -p ${PY} -d scannet200 -c ${CFG_NAME} -n ${EXP_NAME} -g 1"
setsid nohup bash -lc "${CMD}" > "${LOG}" 2>&1 < /dev/null &
PID="$!"
echo "$PID" > "${PID_FILE}"
echo "launched RUN_ID=${RUN_ID} pid=${PID} gpu=${CUDA_DEVICES} log=${LOG}"
echo "{\"run_id\":\"${RUN_ID}\",\"gpu\":\"${CUDA_DEVICES}\",\"pid\":${PID},\"started_at\":$(date +%s)}" > "${LOG_DIR}/start_${RUN_ID}.json"