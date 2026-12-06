#!/usr/bin/env bash
set -u

MODE="${1:-p1}"
TAG="${2:-route21_upr_${MODE}_k1_regis1_gpu67_20260530_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route21_upr_k1"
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

has_oom() {
  local file="$1"
  grep -Eiq 'CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|Tried to allocate' "$file"
}

parse_result() {
  local logfile="$1"
  "${PY}" - "$logfile" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path, errors="ignore").read() if path else ""
patterns = [
    re.compile(
        r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
        r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
    ),
    re.compile(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), "
        r"NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
    ),
]
for pat in patterns:
    matches = pat.findall(text)
    if matches:
        m = matches[-1]
        print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]}")
        break
else:
    print("NO_RESULT")
PY
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

run_one() {
  local dataset="$1"
  local gpu="$2"
  local candidate="$3"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k1_${candidate}.py"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k1_${candidate}_regis1_${TAG}_bs12"
  local train_out="${LOG_DIR}/${dataset}_${candidate}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${candidate}_gpu${gpu}_${TAG}.eval.out"
  local ckpt="${save_path}/model/regis1_model_last.pth"

  log "train launch dataset=${dataset} candidate=${candidate} gpu=${gpu} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list=[regis1] \
    batch_size=12 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} candidate=${candidate} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    if has_oom "${train_out}"; then
      echo "${dataset} ${candidate} train OOM :: ${train_out}" >> "${SUMMARY}"
      return 5
    fi
    echo "${dataset} ${candidate} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} candidate=${candidate} ckpt=${ckpt}"
    echo "${dataset} ${candidate} missing ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} candidate=${candidate} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
    --config-file "${save_path}/config.py" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    weight="${ckpt}" \
    test_pred_on_cpu=True \
    batch_size_test=1 \
    > "${eval_out}" 2>&1
  local eval_rc=$?
  log "eval finish dataset=${dataset} candidate=${candidate} gpu=${gpu} rc=${eval_rc}"
  if [[ "${eval_rc}" -ne 0 ]]; then
    if has_oom "${eval_out}"; then
      echo "${dataset} ${candidate} eval OOM :: ${eval_out}" >> "${SUMMARY}"
      return 5
    fi
    echo "${dataset} ${candidate} eval rc=${eval_rc} :: ${eval_out}" >> "${SUMMARY}"
    return "${eval_rc}"
  fi

  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${candidate} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return 0
}

run_pair() {
  local gpu="$1"
  local dataset_a="$2"
  local candidate_a="$3"
  local dataset_b="$4"
  local candidate_b="$5"

  log "pair launch gpu=${gpu} a=${dataset_a}/${candidate_a} b=${dataset_b}/${candidate_b}"
  (
    run_one "${dataset_a}" "${gpu}" "${candidate_a}"
  ) &
  local pid_a=$!
  (
    run_one "${dataset_b}" "${gpu}" "${candidate_b}"
  ) &
  local pid_b=$!

  wait "${pid_a}"
  local rc_a=$?
  wait "${pid_b}"
  local rc_b=$?
  log "pair finish gpu=${gpu} a=${dataset_a}/${candidate_a}/rc${rc_a} b=${dataset_b}/${candidate_b}/rc${rc_b}"

  if [[ "${rc_a}" -ne 0 ]]; then
    return "${rc_a}"
  fi
  return "${rc_b}"
}

run_wave_queue() {
  local gpu="$1"
  shift
  local rc=0
  while [[ "$#" -gt 0 ]]; do
    local dataset_a="$1"
    local candidate_a="$2"
    local dataset_b="$3"
    local candidate_b="$4"
    shift 4
    run_pair "${gpu}" "${dataset_a}" "${candidate_a}" "${dataset_b}" "${candidate_b}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      log "wave queue stop gpu=${gpu} rc=${rc}"
      return "${rc}"
    fi
  done
  return 0
}

case "${MODE}" in
  p1)
    log "start tag=${TAG} mode=${MODE} candidates=upr_ai095 upr_aioff upr_ps065_ai095 upr_ps055_aioff"
    (
      run_wave_queue 6 \
        scannet200 upr_ai095 scannetpp upr_aioff \
        scannet200 upr_ps065_ai095 scannetpp upr_ps055_aioff
    ) &
    pid6=$!
    (
      run_wave_queue 7 \
        scannetpp upr_ai095 scannet200 upr_aioff \
        scannetpp upr_ps065_ai095 scannet200 upr_ps055_aioff
    ) &
    pid7=$!
    ;;
  *)
    log "unknown MODE=${MODE}; expected p1"
    finish_with_status 2
    ;;
esac

echo "${pid6}" > "${PID_DIR}/gpu6_queue.pid"
echo "${pid7}" > "${PID_DIR}/gpu7_queue.pid"

wait "${pid6}"
rc6=$?
wait "${pid7}"
rc7=$?

log "finish tag=${TAG} mode=${MODE} rc6=${rc6} rc7=${rc7}"
if [[ "${rc6}" -ne 0 ]]; then
  finish_with_status "${rc6}"
fi
finish_with_status "${rc7}"
