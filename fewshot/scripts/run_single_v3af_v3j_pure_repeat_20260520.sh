#!/usr/bin/env bash
set -u

DATASET="${1:?usage: run_single_v3af_v3j_pure_repeat_20260520.sh <scannetpp|scannet200> <gpu_id> [tag]}"
GPU="${2:?usage: run_single_v3af_v3j_pure_repeat_20260520.sh <scannetpp|scannet200> <gpu_id> [tag]}"
TAG="${3:-v3af_v3j_pure_repeat_20260520}"

REPO="/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
MAX_RUNTIME_SECONDS=10800
OOM_WAIT_SECONDS=30

METHOD="v3af_v3j_pure_repeat_control"
CONFIG="semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard"
EXP_NAME="${DATASET}_k5_rcpl_cqg_${METHOD}_regis1_bs12_chunk32768_${TAG}"
LOG_DIR="${REPO}/logs/single_v3af"
RUN_LOG="${LOG_DIR}/${DATASET}_gpu${GPU}_${TAG}.log"

case "${DATASET}" in
  scannetpp)
    INIT_FROM="/duqifei/duqifei/fewshot/gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    BACKBONE="/duqifei/duqifei/fewshot/exp/scannetpp/ptv3_bk/model/model_best.pth"
    ;;
  scannet200)
    INIT_FROM="/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    BACKBONE="/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"
    ;;
  *)
    echo "unknown dataset: ${DATASET}" >&2
    exit 2
    ;;
esac

mkdir -p "${LOG_DIR}"
cd "${REPO}" || exit 1

{
  echo "===== single v3AF pure-v3J repeat start $(date '+%F %T') dataset=${DATASET} gpu=${GPU} tag=${TAG} ====="
  echo "exp=${EXP_NAME}"
  echo "config=${CONFIG}"
  echo "MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS} OOM_WAIT_SECONDS=${OOM_WAIT_SECONDS}"
} >> "${RUN_LOG}"

(
  sleep "${MAX_RUNTIME_SECONDS}"
  if pgrep -f "${EXP_NAME}" >/dev/null 2>&1; then
    echo "----- $(date '+%F %T') watchdog timeout; stopping ${EXP_NAME} -----" >> "${RUN_LOG}"
    pkill -TERM -f "${EXP_NAME}" || true
    sleep 20
    pkill -KILL -f "${EXP_NAME}" || true
  fi
) &
WATCHDOG_PID=$!

"${PY}" scripts/auto_resume_train.py \
  --dataset "${DATASET}" \
  --config "${CONFIG}" \
  --exp-name "${EXP_NAME}" \
  --gpu "${GPU}" \
  --auto-select-between-gpus "${GPU}" \
  --num-gpus 1 \
  --python "${PY}" \
  --bs-list 12 \
  --max-attempts 80 \
  --oom-fallback-bs 12 \
  --recovery-bs-list 12 \
  --regis regis1 \
  --poll-seconds 2 \
  --retry-oom-exhausted \
  --oom-exhausted-wait-seconds "${OOM_WAIT_SECONDS}" \
  --oom-exhausted-max-retries 0 \
  --rcpl-chunk-list 32768 \
  --no-auto-speedup-on-idle \
  --no-epoch-rebatch \
  --init-from "${INIT_FROM}" \
  --option regis_train_list=[regis1] \
  --option rcpl_similarity_chunk_size=32768 \
  --option num_worker=8 \
  --option test_pred_on_cpu=True \
  --option batch_size_val=1 \
  --option batch_size_test=1 \
  --option epoch=20 \
  --option eval_epoch=20 \
  --option backbone_weight="${BACKBONE}"
RC=$?

kill "${WATCHDOG_PID}" >/dev/null 2>&1 || true
wait "${WATCHDOG_PID}" >/dev/null 2>&1 || true

FINAL_STATUS="missing"
STATE_FILE="exp/${DATASET}/${EXP_NAME}/supervisor_state.json"
if [ -f "${STATE_FILE}" ]; then
  FINAL_STATUS="$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status","unknown"))' "${STATE_FILE}" 2>/dev/null || echo unreadable)"
fi

{
  echo "----- $(date '+%F %T') single v3AF pure-v3J repeat done rc=${RC} final_status=${FINAL_STATUS} -----"
  echo "===== single v3AF pure-v3J repeat end $(date '+%F %T') dataset=${DATASET} gpu=${GPU} tag=${TAG} ====="
} >> "${RUN_LOG}"

exit "${RC}"
