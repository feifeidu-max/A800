#!/usr/bin/env bash
set -u

TAG="${1:-route21_p4_ai095_fgtight_full5_gpu67_20260530_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route21_p4_ai095_fgtight"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"
CANDIDATE="upr_ai095_nbmix_fgtight"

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
  local split="$2"
  local gpu="$3"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k1_${CANDIDATE}.py"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k1_${CANDIDATE}_${split}_${TAG}_bs12"
  local train_out="${LOG_DIR}/${dataset}_${split}_${CANDIDATE}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${split}_${CANDIDATE}_gpu${gpu}_${TAG}.eval.out"
  local ckpt="${save_path}/model/${split}_model_last.pth"

  log "train launch dataset=${dataset} split=${split} candidate=${CANDIDATE} gpu=${gpu} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list=["${split}"] \
    batch_size=12 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} split=${split} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    if has_oom "${train_out}"; then
      echo "${dataset} ${split} ${CANDIDATE} train OOM :: ${train_out}" >> "${SUMMARY}"
      return 5
    fi
    echo "${dataset} ${split} ${CANDIDATE} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} split=${split} ckpt=${ckpt}"
    echo "${dataset} ${split} ${CANDIDATE} missing ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} split=${split} gpu=${gpu}"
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
  log "eval finish dataset=${dataset} split=${split} gpu=${gpu} rc=${eval_rc}"
  if [[ "${eval_rc}" -ne 0 ]]; then
    if has_oom "${eval_out}"; then
      echo "${dataset} ${split} ${CANDIDATE} eval OOM :: ${eval_out}" >> "${SUMMARY}"
      return 5
    fi
    echo "${dataset} ${split} ${CANDIDATE} eval rc=${eval_rc} :: ${eval_out}" >> "${SUMMARY}"
    return "${eval_rc}"
  fi

  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${split} ${CANDIDATE} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return 0
}

run_pair() {
  local gpu="$1"
  local dataset_a="$2"
  local split_a="$3"
  local dataset_b="$4"
  local split_b="$5"

  log "pair launch gpu=${gpu} a=${dataset_a}/${split_a} b=${dataset_b}/${split_b}"
  (
    run_one "${dataset_a}" "${split_a}" "${gpu}"
  ) &
  local pid_a=$!
  (
    run_one "${dataset_b}" "${split_b}" "${gpu}"
  ) &
  local pid_b=$!

  wait "${pid_a}"
  local rc_a=$?
  wait "${pid_b}"
  local rc_b=$?
  log "pair finish gpu=${gpu} a=${dataset_a}/${split_a}/rc${rc_a} b=${dataset_b}/${split_b}/rc${rc_b}"

  if [[ "${rc_a}" -ne 0 ]]; then
    return "${rc_a}"
  fi
  return "${rc_b}"
}

log "start tag=${TAG} mode=P4 candidate=${CANDIDATE} splits=regis2..regis5"
(
  run_pair 6 scannet200 regis2 scannetpp regis2 || exit $?
  run_pair 6 scannet200 regis4 scannetpp regis4 || exit $?
) &
pid6=$!
(
  run_pair 7 scannetpp regis3 scannet200 regis3 || exit $?
  run_pair 7 scannetpp regis5 scannet200 regis5 || exit $?
) &
pid7=$!

echo "${pid6}" > "${PID_DIR}/gpu6_queue.pid"
echo "${pid7}" > "${PID_DIR}/gpu7_queue.pid"

wait "${pid6}"
rc6=$?
wait "${pid7}"
rc7=$?

log "finish tag=${TAG} rc6=${rc6} rc7=${rc7}"
if [[ "${rc6}" -ne 0 ]]; then
  finish_with_status "${rc6}"
fi
finish_with_status "${rc7}"
