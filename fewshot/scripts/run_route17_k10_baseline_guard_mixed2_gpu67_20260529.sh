#!/usr/bin/env bash
set -u

TAG="${1:-route17_k10_baseline_guard_mixed2_gpu67_20260529_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route17_k10_baseline_guard_mixed2"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
MAIN_LOG="${LOG_DIR}/${TAG}.log"
SUP_PID="${LOG_DIR}/supervisor_${TAG}.pid"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"
BS="${BS:-12}"
NUM_WORKER="${NUM_WORKER:-15}"
CHUNK="${CHUNK:-32768}"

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
    baseline) echo "semseg-pt-v3m1-0-gfsregistrain_k10.py" ;;
    guard) echo "semseg-pt-v3m1-0-gfsregistrain_k10_rcpl_cqg_v3_base_singleton_guard.py" ;;
    *) return 1 ;;
  esac
}

slug_for() {
  case "$1" in
    baseline) echo "baseline_original" ;;
    guard) echo "rccs_guard" ;;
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

run_one() {
  local dataset="$1"
  local method="$2"
  local split="$3"
  local gpu="$4"
  local config_name method_slug config backbone save_path train_out eval_out ckpt

  config_name="$(config_for "${method}")" || return 1
  method_slug="$(slug_for "${method}")" || return 1
  config="configs/${dataset}/${config_name}"
  backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  save_path="exp/${dataset}/${dataset}_k10_${method_slug}_${split}_${TAG}_bs${BS}"
  train_out="${LOG_DIR}/${dataset}_${method_slug}_${split}_gpu${gpu}_${TAG}.train.out"
  eval_out="${LOG_DIR}/${dataset}_${method_slug}_${split}_gpu${gpu}_${TAG}.eval.out"
  ckpt="${save_path}/model/${split}_model_last.pth"

  if [[ ! -f "${config}" || ! -f "${backbone}" ]]; then
    log "missing input dataset=${dataset} method=${method_slug} split=${split} config=${config} backbone=${backbone}"
    echo "${dataset} ${method_slug} ${split} missing input" >> "${SUMMARY}"
    return 1
  fi

  log "train launch dataset=${dataset} method=${method_slug} split=${split} gpu=${gpu} bs=${BS} workers=${NUM_WORKER} save_path=${save_path}"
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
    epoch=20 \
    eval_epoch=20 \
    rcpl_similarity_chunk_size="${CHUNK}" \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} method=${method_slug} split=${split} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} ${method_slug} ${split} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} method=${method_slug} split=${split} ckpt=${ckpt}"
    echo "${dataset} ${method_slug} ${split} missing_ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} method=${method_slug} split=${split} gpu=${gpu}"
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
  local result
  result="$(parse_result "${save_path}/test.log")"
  log "eval finish dataset=${dataset} method=${method_slug} split=${split} gpu=${gpu} rc=${eval_rc} ${result}"
  echo "${dataset} ${method_slug} ${split} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_chain() {
  local gpu="$1"
  shift
  local rc=0
  local i=0
  while [[ "$#" -gt 0 ]]; do
    local dataset="$1"
    local method="$2"
    local split="$3"
    shift 3
    i=$((i + 1))
    log "chain gpu=${gpu} step=${i} dataset=${dataset} method=${method} split=${split}"
    run_one "${dataset}" "${method}" "${split}" "${gpu}" || rc=$?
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

log "start tag=${TAG}; Route17 k10 baseline+guard regis1-5; GPU6/GPU7 only; mixed two-concurrent serial chains after route16 four-concurrent shm failure; bs=${BS}; workers=${NUM_WORKER}; chunk=${CHUNK}"

(
  run_chain 6 \
    scannet200 baseline regis1 \
    scannetpp guard regis1 \
    scannet200 baseline regis2 \
    scannetpp guard regis2 \
    scannet200 baseline regis3 \
    scannetpp guard regis3 \
    scannet200 baseline regis4 \
    scannetpp guard regis4 \
    scannet200 baseline regis5 \
    scannetpp guard regis5
) &
pid6=$!
echo "${pid6}" > "${PID_DIR}/gpu6_chain.pid"

(
  run_chain 7 \
    scannetpp baseline regis1 \
    scannet200 guard regis1 \
    scannetpp baseline regis2 \
    scannet200 guard regis2 \
    scannetpp baseline regis3 \
    scannet200 guard regis3 \
    scannetpp baseline regis4 \
    scannet200 guard regis4 \
    scannetpp baseline regis5 \
    scannet200 guard regis5
) &
pid7=$!
echo "${pid7}" > "${PID_DIR}/gpu7_chain.pid"

rc=0
wait "${pid6}"
rc6=$?
wait "${pid7}"
rc7=$?
if [[ "${rc6}" -ne 0 ]]; then rc="${rc6}"; fi
if [[ "${rc7}" -ne 0 && "${rc}" -eq 0 ]]; then rc="${rc7}"; fi

log "finish tag=${TAG} rc=${rc} gpu6_rc=${rc6} gpu7_rc=${rc7}"
finish_with_status "${rc}"
