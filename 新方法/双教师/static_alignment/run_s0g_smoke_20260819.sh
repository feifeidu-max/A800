#!/usr/bin/env bash
# S0-G 1-epoch smoke: vanilla PS + original GFS-VL student + AI-off, single GPU (0-2 rule).
set -u
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-official"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
RUN_ID="s0g_phase2_k1_scannet200_regis1_aioff_smoke_20260819"
CFG_NAME="s0g_phase2_k1_scannet200_regis1_aioff_smoke_20260819"
EXP_NAME="${RUN_ID}"
CUDA_DEVICES="${CUDA_DEVICES:-2}"
LOG_DIR="${ROOT}/logs/${RUN_ID}"
LOG="${LOG_DIR}/${RUN_ID}.train.out"
PID_FILE="${LOG_DIR}/${RUN_ID}.pid"

mkdir -p "${LOG_DIR}"
if [[ -e "${PID_FILE}" ]]; then
  echo "Refusing to reuse existing run: ${RUN_ID}" >&2
  exit 2
fi

cd "${REPO}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
CMD=("${PY}" tools/train.py --config-file "configs/scannet200/${CFG_NAME}.py" --num-gpus 1
     --options save_path="exp/scannet200/${EXP_NAME}" audit_max_batches=-1 batch_size_val=1 batch_size_test=1 num_worker=0)
setsid nohup "${CMD[@]}" > "${LOG}" 2>&1 < /dev/null &
PID="$!"
echo "$PID" > "${PID_FILE}"
echo "launched RUN_ID=${RUN_ID} pid=${PID} gpu=${CUDA_DEVICES} log=${LOG}"