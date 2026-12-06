#!/usr/bin/env bash
set -u

TAG="${1:-route32_k1_gfsvl_baseline_full5_gpu45_20260602_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route32_k1_gfsvl_baseline_full5"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
MAIN_LOG="${LOG_DIR}/${TAG}.log"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"
BS="${BS:-12}"
NUM_WORKER="${NUM_WORKER:-15}"
CHUNK="${CHUNK:-32768}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-240}"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

: > "${SUMMARY}"
: > "${SUP_LOG}"
: > "${MAIN_LOG}"
rm -f "${DONE_MARK}"

log() {
  local msg="[$(date '+%F %T')] $*"
  echo "${msg}" | tee -a "${SUP_LOG}" "${MAIN_LOG}"
}

oom_seen() {
  local path="$1"
  [[ -f "${path}" ]] || return 1
  grep -Eiq "CUDA out of memory|torch\.OutOfMemoryError|out of memory|CUDNN_STATUS_ALLOC_FAILED|failed to allocate" "${path}"
}

gpu_has_load() {
  local gpu="$1"
  local line used util
  line="$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "${gpu}" 2>/dev/null | head -n 1 || true)"
  used="$(echo "${line}" | awk -F',' '{gsub(/ /, "", $1); print $1}')"
  util="$(echo "${line}" | awk -F',' '{gsub(/ /, "", $2); print $2}')"
  [[ "${used:-0}" =~ ^[0-9]+$ ]] || used=0
  [[ "${util:-0}" =~ ^[0-9]+$ ]] || util=0
  [[ "${used}" -gt 1000 || "${util}" -gt 0 ]]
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

monitor_cmd() {
  local gpu="$1"
  local label="$2"
  local out="$3"
  shift 3

  log "launch ${label} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "$@" > "${out}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${PID_DIR}/${label}.pid"

  local loaded=0
  local start now
  start="$(date +%s)"
  while kill -0 "${pid}" 2>/dev/null; do
    if oom_seen "${out}"; then
      log "OOM detected ${label}; killing pid=${pid}; log=${out}"
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
      return 99
    fi
    if [[ "${loaded}" -eq 0 ]] && gpu_has_load "${gpu}"; then
      loaded=1
      log "confirmed gpu load ${label} gpu=${gpu}"
    fi
    now="$(date +%s)"
    if [[ "${loaded}" -eq 0 && $((now - start)) -ge "${LOAD_TIMEOUT}" ]]; then
      log "no GPU load confirmed before timeout ${label}; killing pid=${pid}; log=${out}"
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
      return 98
    fi
    sleep 5
  done

  wait "${pid}"
  local rc=$?
  if oom_seen "${out}"; then
    log "OOM detected after exit ${label}; log=${out}"
    return 99
  fi
  log "finish ${label} rc=${rc}"
  return "${rc}"
}

run_one() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k1.py"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k1_baseline_original_${split}_${TAG}_bs${BS}"
  local ckpt="${save_path}/model/${split}_model_last.pth"
  local train_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.eval.out"

  if [[ ! -f "${config}" || ! -f "${backbone}" ]]; then
    log "missing input dataset=${dataset} split=${split} config=${config} backbone=${backbone}"
    echo "${dataset} ${split} missing_input config=${config} backbone=${backbone}" >> "${SUMMARY}"
    return 1
  fi

  monitor_cmd "${gpu}" "train_${dataset}_${split}" "${train_out}" "${PY}" tools/train.py \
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
    rcpl_similarity_chunk_size="${CHUNK}"
  local train_rc=$?
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} ${split} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    log "missing ckpt dataset=${dataset} split=${split} ckpt=${ckpt}"
    echo "${dataset} ${split} missing_ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  monitor_cmd "${gpu}" "eval_${dataset}_${split}" "${eval_out}" "${PY}" tools/test.py \
    --config-file "${save_path}/config.py" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    weight="${ckpt}" \
    test_pred_on_cpu=True \
    batch_size_test=1
  local eval_rc=$?
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} baseline_original ${split} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local split rc
  for split in regis1 regis2 regis3 regis4 regis5; do
    run_one "${dataset}" "${split}" "${gpu}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      return "${rc}"
    fi
  done
  return 0
}

append_aggregate() {
  "${PY}" - "${SUMMARY}" <<'PY'
from __future__ import annotations
import re
import sys
from collections import defaultdict

path = sys.argv[1]
text = open(path, encoding="utf-8", errors="ignore").read()
pat = re.compile(
    r"^(scannet200|scannetpp)\s+baseline_original\s+(regis\d)\s+test\s+"
    r"mIoU=([0-9.\-]+)\s+Base=([0-9.\-]+)\s+Novel=([0-9.\-]+)\s+HM=([0-9.\-]+)"
)
groups = defaultdict(list)
for line in text.splitlines():
    m = pat.search(line)
    if not m:
        continue
    groups[m.group(1)].append({
        "split": m.group(2),
        "mIoU": float(m.group(3)),
        "Base": float(m.group(4)),
        "Novel": float(m.group(5)),
        "HM": float(m.group(6)),
    })

with open(path, "a", encoding="utf-8") as f:
    f.write("\n[aggregate]\n")
    for dataset in sorted(groups):
        rows = groups[dataset]
        if len(rows) != 5:
            f.write(f"{dataset} incomplete n={len(rows)}\n")
            continue
        f.write(
            f"{dataset} baseline_original full5 "
            f"mIoU={sum(r['mIoU'] for r in rows)/5:.4f} "
            f"Base={sum(r['Base'] for r in rows)/5:.4f} "
            f"Novel={sum(r['Novel'] for r in rows)/5:.4f} "
            f"HM={sum(r['HM'] for r in rows)/5:.4f} "
            f"minHM={min(r['HM'] for r in rows):.4f} "
            f"maxHM={max(r['HM'] for r in rows):.4f}\n"
        )
PY
}

finish_with_status() {
  local rc="$1"
  append_aggregate || true
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; k1 GFS-VL baseline_original full5; GPU4=scannet200 serial; GPU5=scannetpp serial; bs=${BS}; workers=${NUM_WORKER}"

(
  run_dataset scannet200 4
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_gpu4_queue.pid"

(
  run_dataset scannetpp 5
) &
pidpp=$!
echo "${pidpp}" > "${PID_DIR}/scannetpp_gpu5_queue.pid"

rc=0
wait "${pid200}"
rc200=$?
wait "${pidpp}"
rcpp=$?
if [[ "${rc200}" -ne 0 ]]; then rc="${rc200}"; fi
if [[ "${rcpp}" -ne 0 && "${rc}" -eq 0 ]]; then rc="${rcpp}"; fi

log "finish tag=${TAG} rc=${rc} rc200=${rc200} rcpp=${rcpp}"
finish_with_status "${rc}"
