#!/usr/bin/env bash
set -u

MODE="${1:-smoke}"
TAG="${2:-route20_sfr_k1_${MODE}_gpu67_20260530_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route20_sfr_k1"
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

run_queue() {
  local gpu="$1"
  shift
  local rc=0
  while [[ "$#" -gt 0 ]]; do
    local dataset="$1"
    local candidate="$2"
    shift 2
    run_one "${dataset}" "${gpu}" "${candidate}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      log "queue stop gpu=${gpu} dataset=${dataset} candidate=${candidate} rc=${rc}"
      return "${rc}"
    fi
  done
  return 0
}

case "${MODE}" in
  smoke)
    CANDIDATES=("safa_support_w002" "safa_gated_w005_m0")
    ;;
  first)
    CANDIDATES=(
      "safa_support_w002"
      "safa_support_w005"
      "safa_gated_w005_m0"
      "safa_gated_w005_m025"
      "safa_lite_w002"
      "safa_lite_w005"
    )
    ;;
  *)
    log "unknown MODE=${MODE}; expected smoke or first"
    finish_with_status 2
    ;;
esac

log "start tag=${TAG} mode=${MODE} candidates=${CANDIDATES[*]}"

if [[ "${MODE}" == "smoke" ]]; then
  (
    run_queue 6 scannet200 safa_support_w002 scannetpp safa_gated_w005_m0
  ) &
  pid6=$!
  (
    run_queue 7 scannetpp safa_support_w002 scannet200 safa_gated_w005_m0
  ) &
  pid7=$!
else
  (
    for candidate in "${CANDIDATES[0]}" "${CANDIDATES[2]}" "${CANDIDATES[4]}"; do
      run_one scannet200 6 "${candidate}" || exit $?
      run_one scannetpp 6 "${candidate}" || exit $?
    done
  ) &
  pid6=$!
  (
    for candidate in "${CANDIDATES[1]}" "${CANDIDATES[3]}" "${CANDIDATES[5]}"; do
      run_one scannetpp 7 "${candidate}" || exit $?
      run_one scannet200 7 "${candidate}" || exit $?
    done
  ) &
  pid7=$!
fi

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
