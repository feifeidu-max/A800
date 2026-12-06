#!/usr/bin/env bash
set -u

TAG="${1:-gfsvl_original_vs_ps055_regis3_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/gfsvl_ps055_regis3"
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

parse_result() {
  local logfile="$1"
  "${PY}" - "$logfile" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path, errors="ignore").read() if path else ""
pat = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)
matches = pat.findall(text)
if matches:
    m = matches[-1]
    print(
        f"mIoU={m[0]} Base={m[1]} Novel={m[2]} "
        f"HM={m[3]} mAcc={m[4]} allAcc={m[5]}"
    )
else:
    print("NO_RESULT")
PY
}

run_one() {
  local dataset="$1"
  local gpu="$2"
  local variant="$3"
  local config
  if [[ "${variant}" == "original" ]]; then
    config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5.py"
  else
    config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_ps055.py"
  fi
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k5_${variant}_regis3_${TAG}_direct_bs12"
  local train_out="${LOG_DIR}/${dataset}_${variant}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${variant}_gpu${gpu}_${TAG}.eval.out"
  local ckpt="${save_path}/model/regis3_model_last.pth"

  log "train launch dataset=${dataset} variant=${variant} gpu=${gpu} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list=[regis3] \
    batch_size=12 \
    num_worker=8 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} variant=${variant} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} ${variant} regis3 train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} variant=${variant} ckpt=${ckpt}"
    echo "${dataset} ${variant} regis3 missing ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} variant=${variant} gpu=${gpu}"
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
  log "eval finish dataset=${dataset} variant=${variant} gpu=${gpu} rc=${eval_rc}"
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${variant} regis3 test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_dataset_pair() {
  local dataset="$1"
  local gpu="$2"
  run_one "${dataset}" "${gpu}" original || return $?
  run_one "${dataset}" "${gpu}" ps055 || return $?
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; original vs ps055 regis3 paired validation; ScanNet200 GPU6; ScanNet++ GPU7"

(
  run_dataset_pair scannet200 6
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_queue.pid"

(
  run_dataset_pair scannetpp 7
) &
pidpp=$!
echo "${pidpp}" > "${PID_DIR}/scannetpp_queue.pid"

wait "${pid200}"
rc200=$?
wait "${pidpp}"
rcpp=$?

log "finish tag=${TAG} rc200=${rc200} rcpp=${rcpp}"
if [[ "${rc200}" -ne 0 ]]; then
  finish_with_status "${rc200}"
fi
finish_with_status "${rcpp}"
