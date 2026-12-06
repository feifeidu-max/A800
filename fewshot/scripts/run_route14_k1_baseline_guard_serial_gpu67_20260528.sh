#!/usr/bin/env bash
set -u

TAG="${1:-route14_k1_baseline_guard_serial_gpu67_20260528_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route14_k1_baseline_guard_serial"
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
    baseline) echo "semseg-pt-v3m1-0-gfsregistrain_k1.py" ;;
    guard) echo "semseg-pt-v3m1-0-gfsregistrain_k1_rcpl_cqg_v3_base_singleton_guard.py" ;;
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
  save_path="exp/${dataset}/${dataset}_k1_${method_slug}_${split}_${TAG}_bs${BS}"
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
  local dataset="$1"
  local gpu="$2"
  local method split
  for method in baseline guard; do
    for split in regis1 regis2 regis3 regis4 regis5; do
      run_one "${dataset}" "${method}" "${split}" "${gpu}" || return "$?"
    done
  done
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  rm -f "${SUP_PID}"
  exit "${rc}"
}

log "start tag=${TAG}; Route14 k1 baseline+guard serial chains; GPU6=scannet200 regis1-5; GPU7=scannetpp regis1-5; bs=${BS}; workers=${NUM_WORKER}"

(
  run_chain scannet200 6
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_gpu6_queue.pid"

(
  run_chain scannetpp 7
) &
pidpp=$!
echo "${pidpp}" > "${PID_DIR}/scannetpp_gpu7_queue.pid"

rc=0
wait "${pid200}"
rc200=$?
wait "${pidpp}"
rcpp=$?
if [[ "${rc200}" -ne 0 ]]; then rc="${rc200}"; fi
if [[ "${rcpp}" -ne 0 && "${rc}" -eq 0 ]]; then rc="${rcpp}"; fi

log "finish tag=${TAG} rc=${rc}"
finish_with_status "${rc}"
