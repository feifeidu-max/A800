#!/usr/bin/env bash
set -u

TAG="${1:-route25_mer_sg_lite_p1_regis1_gpu67_20260601_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route25_mer_sg_lite_p1"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
MAIN_LOG="${LOG_DIR}/${TAG}.log"
SUP_PID="${LOG_DIR}/supervisor_${TAG}.pid"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"
BS="${BS:-12}"
NUM_WORKER="${NUM_WORKER:-15}"
CHUNK="${CHUNK:-32768}"
EPOCH="${EPOCH:-20}"
EVAL_EPOCH="${EVAL_EPOCH:-20}"
RUN_GPU6="${RUN_GPU6:-1}"
RUN_GPU7="${RUN_GPU7:-1}"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "$$" > "${SUP_PID}"
: > "${SUMMARY}"
: > "${SUP_LOG}"
: > "${MAIN_LOG}"
rm -f "${DONE_MARK}"

log() {
  local msg="[$(date '+%F %T')] $*"
  echo "${msg}" | tee -a "${SUP_LOG}" "${MAIN_LOG}"
}

config_for() {
  case "$1" in
    1) echo "semseg-pt-v3m1-0-gfsregistrain_k1_rcpl_mer_sg_lite.py" ;;
    5) echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_mer_sg_lite.py" ;;
    *) return 1 ;;
  esac
}

parse_result() {
  local logfile="$1"
  "${PY}" - "${logfile}" <<'PY'
import re
import sys

path = sys.argv[1]
try:
    text = open(path, encoding="utf-8", errors="ignore").read()
except OSError:
    text = ""
patterns = [
    re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc ([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)"),
    re.compile(r"Eval result: Final mIoU: ([0-9.\-]+), BASE: ([0-9.\-]+), NOVEL: ([0-9.\-]+), hm_mIoU: ([0-9.\-]+)"),
]
for pat in patterns:
    matches = pat.findall(text)
    if not matches:
        continue
    m = matches[-1]
    if len(m) == 6:
        print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]} mAcc={m[4]} allAcc={m[5]}")
    else:
        print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]}")
    break
else:
    print("NO_RESULT")
PY
}

has_oom() {
  local logfile="$1"
  [[ -f "${logfile}" ]] || return 1
  grep -Eiq "CUDA out of memory|torch.OutOfMemoryError|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|can't allocate memory" "${logfile}"
}

run_one() {
  local dataset="$1"
  local shot="$2"
  local split="$3"
  local gpu="$4"
  local config_name config backbone save_path train_out eval_out ckpt

  config_name="$(config_for "${shot}")" || return 1
  config="configs/${dataset}/${config_name}"
  backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  save_path="exp/${dataset}/${dataset}_k${shot}_rcpl_mer_sg_lite_${split}_${TAG}_bs${BS}"
  train_out="${LOG_DIR}/${dataset}_k${shot}_mer_sg_lite_${split}_gpu${gpu}_${TAG}.train.out"
  eval_out="${LOG_DIR}/${dataset}_k${shot}_mer_sg_lite_${split}_gpu${gpu}_${TAG}.eval.out"
  ckpt="${save_path}/model/${split}_model_last.pth"

  if [[ ! -f "${config}" || ! -f "${backbone}" ]]; then
    log "missing input dataset=${dataset} shot=${shot} split=${split} config=${config} backbone=${backbone}"
    echo "${dataset} k${shot} mer_sg_lite ${split} missing input" >> "${SUMMARY}"
    return 1
  fi

  log "train launch dataset=${dataset} shot=${shot} split=${split} gpu=${gpu} bs=${BS} workers=${NUM_WORKER} epoch=${EPOCH} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list="[${split}]" \
    batch_size="${BS}" \
    num_worker="${NUM_WORKER}" \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch="${EPOCH}" \
    eval_epoch="${EVAL_EPOCH}" \
    rcpl_similarity_chunk_size="${CHUNK}" \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} shot=${shot} split=${split} gpu=${gpu} rc=${train_rc}"
  if has_oom "${train_out}"; then
    echo "${dataset} k${shot} mer_sg_lite ${split} train OOM :: ${train_out}" >> "${SUMMARY}"
    return 88
  fi
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} k${shot} mer_sg_lite ${split} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} shot=${shot} split=${split} ckpt=${ckpt}"
    echo "${dataset} k${shot} mer_sg_lite ${split} missing_ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} shot=${shot} split=${split} gpu=${gpu}"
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
  if has_oom "${eval_out}"; then
    echo "${dataset} k${shot} mer_sg_lite ${split} eval OOM :: ${eval_out}" >> "${SUMMARY}"
    return 88
  fi
  local result
  result="$(parse_result "${save_path}/test.log")"
  log "eval finish dataset=${dataset} shot=${shot} split=${split} gpu=${gpu} rc=${eval_rc} ${result}"
  echo "${dataset} k${shot} mer_sg_lite ${split} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_chain() {
  local gpu="$1"
  shift
  local rc=0
  local i=0
  while [[ "$#" -gt 0 ]]; do
    local dataset="$1"
    local shot="$2"
    local split="$3"
    shift 3
    i=$((i + 1))
    log "chain gpu=${gpu} step=${i} dataset=${dataset} shot=${shot} split=${split}"
    run_one "${dataset}" "${shot}" "${split}" "${gpu}" || rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      log "chain gpu=${gpu} stop step=${i} rc=${rc}"
      return "${rc}"
    fi
  done
  return 0
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  rm -f "${SUP_PID}"
  exit "${rc}"
}

log "start tag=${TAG}; Route25 MER-SG-lite P1 regis1; GPU6=k5 mixed datasets enabled=${RUN_GPU6}; GPU7=k1 mixed datasets enabled=${RUN_GPU7}; bs=${BS}; workers=${NUM_WORKER}; epoch=${EPOCH}; chunk=${CHUNK}"

pid6=""
pid7=""
if [[ "${RUN_GPU6}" == "1" ]]; then
  (
    run_chain 6 \
      scannet200 5 regis1 \
      scannetpp 5 regis1
  ) &
  pid6=$!
  echo "${pid6}" > "${PID_DIR}/gpu6_k5_mixed_queue.pid"
fi

if [[ "${RUN_GPU7}" == "1" ]]; then
  (
    run_chain 7 \
      scannet200 1 regis1 \
      scannetpp 1 regis1
  ) &
  pid7=$!
  echo "${pid7}" > "${PID_DIR}/gpu7_k1_mixed_queue.pid"
fi

if [[ -z "${pid6}" && -z "${pid7}" ]]; then
  log "no queue enabled; set RUN_GPU6=1 and/or RUN_GPU7=1"
  finish_with_status 2
fi

rc=0
rc6=0
rc7=0
if [[ -n "${pid6}" ]]; then
  wait "${pid6}"
  rc6=$?
fi
if [[ -n "${pid7}" ]]; then
  wait "${pid7}"
  rc7=$?
fi
if [[ "${rc6}" -ne 0 ]]; then rc="${rc6}"; fi
if [[ "${rc7}" -ne 0 && "${rc}" -eq 0 ]]; then rc="${rc7}"; fi

log "finish tag=${TAG} rc=${rc} gpu6_rc=${rc6} gpu7_rc=${rc7}"
finish_with_status "${rc}"
