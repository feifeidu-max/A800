#!/usr/bin/env bash
set -u

TAG="${1:-gfsvl_ps055_risk_policy_v2_regis13_mixed_gpu67_20260526_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/gfsvl_ps055_risk_policy_v2_regis13"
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
  local split="$3"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_ps055_risk_policy_v2.py"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k5_ps055_risk_policy_v2_${split}_${TAG}_direct_bs12"
  local train_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.eval.out"
  local ckpt="${save_path}/model/${split}_model_last.pth"

  log "train launch dataset=${dataset} split=${split} gpu=${gpu} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list="[${split}]" \
    batch_size=12 \
    num_worker=8 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} split=${split} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} ${split} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} split=${split} ckpt=${ckpt}"
    echo "${dataset} ${split} missing ckpt=${ckpt}" >> "${SUMMARY}"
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
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ps055_risk_policy_v2 ${split} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; Route10 B3-v2 local-only risk seed + raised AI; GPU6 regis1 mixed; GPU7 regis3 mixed; bs=12"

run_one scannet200 6 regis1 &
pid_200_r1=$!
echo "${pid_200_r1}" > "${PID_DIR}/scannet200_regis1_gpu6.pid"

run_one scannetpp 6 regis1 &
pid_pp_r1=$!
echo "${pid_pp_r1}" > "${PID_DIR}/scannetpp_regis1_gpu6.pid"

run_one scannet200 7 regis3 &
pid_200_r3=$!
echo "${pid_200_r3}" > "${PID_DIR}/scannet200_regis3_gpu7.pid"

run_one scannetpp 7 regis3 &
pid_pp_r3=$!
echo "${pid_pp_r3}" > "${PID_DIR}/scannetpp_regis3_gpu7.pid"

rc=0
for pid in "${pid_200_r1}" "${pid_pp_r1}" "${pid_200_r3}" "${pid_pp_r3}"; do
  wait "${pid}"
  child_rc=$?
  if [[ "${child_rc}" -ne 0 ]]; then
    rc="${child_rc}"
  fi
done

log "finish tag=${TAG} rc=${rc}"
finish_with_status "${rc}"
