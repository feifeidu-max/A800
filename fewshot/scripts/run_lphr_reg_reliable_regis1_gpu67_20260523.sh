#!/usr/bin/env bash
set -u

TAG="${1:-lphr_reg_reliable_regis1_gpu67_20260523_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/lphr_reg_reliable"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/${TAG}.log"
}

run_one() {
  local dataset="$1"
  local gpu="$2"
  local config="semseg-pt-v3m1-0-gfsregistrain_k5_lphr_reg_reliable"
  local exp_name="${dataset}_k5_lphr_reg_reliable_regis1_${TAG}"
  local save_path="${REPO}/exp/${dataset}/${exp_name}_direct_bs12"
  local backbone_weight="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local train_out="${LOG_DIR}/${dataset}_gpu${gpu}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_gpu${gpu}_${TAG}.eval.out"
  local cfg="${save_path}/config.py"
  local ckpt="${save_path}/model/regis1_model_last.pth"
  local train_pid eval_pid rc

  log "train launch dataset=${dataset} gpu=${gpu} save_path=${save_path}"
  (
    cd "${REPO}" || exit 1
    PYTHONPATH="${REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
      --config-file "configs/${dataset}/${config}.py" \
      --num-gpus 1 \
      --options \
      "save_path=${save_path}" \
      "backbone_weight=${backbone_weight}" \
      "regis_train_list=[regis1]" \
      "lphr_anchor_weight=0.05" \
      "lphr_reliability_anchor=True" \
      "lphr_reliability_count_thr=2000.0" \
      "lphr_reliability_margin_scale=2.0" \
      "lphr_reliability_min_weight=0.1" \
      "batch_size=12" \
      "num_worker=8" \
      "test_pred_on_cpu=True" \
      "batch_size_val=1" \
      "batch_size_test=1" \
      "epoch=20" \
      "eval_epoch=20"
  ) > "${train_out}" 2>&1 &
  train_pid=$!
  echo "${train_pid}" > "${PID_DIR}/${dataset}_train.pid"
  wait "${train_pid}"
  rc=$?
  log "train finish dataset=${dataset} gpu=${gpu} rc=${rc} pid=${train_pid}"
  if [[ "${rc}" -ne 0 ]]; then
    return "${rc}"
  fi

  if [[ ! -f "${cfg}" || ! -f "${ckpt}" ]]; then
    log "eval skip missing cfg/ckpt dataset=${dataset} cfg=${cfg} ckpt=${ckpt}"
    return 1
  fi

  log "eval launch dataset=${dataset} gpu=${gpu}"
  (
    cd "${REPO}" || exit 1
    PYTHONPATH="${REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
      --config-file "${cfg}" \
      --num-gpus 1 \
      --options \
      "save_path=${save_path}" \
      "weight=${ckpt}" \
      "batch_size_test=1" \
      "test_pred_on_cpu=True"
  ) > "${eval_out}" 2>&1 &
  eval_pid=$!
  echo "${eval_pid}" > "${PID_DIR}/${dataset}_eval.pid"
  wait "${eval_pid}"
  rc=$?
  log "eval finish dataset=${dataset} gpu=${gpu} rc=${rc} pid=${eval_pid}"
  return "${rc}"
}

parse_results() {
  "${PY}" - "${REPO}" "${TAG}" "${SUMMARY}" <<'PY'
from pathlib import Path
import re
import sys

repo = Path(sys.argv[1])
tag = sys.argv[2]
summary = Path(sys.argv[3])
val_re = re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)")
rows = []
for pattern in (f"exp/*/*{tag}*/train.log", f"exp/*/*{tag}*/test.log"):
    for f in repo.glob(pattern):
        matches = val_re.findall(f.read_text(errors="ignore"))
        if matches:
            vals = tuple(float(x) for x in matches[-1])
            rows.append((str(f), vals))
with summary.open("w", encoding="utf-8") as w:
    w.write(f"[{tag}] LPHR-Reg-R reliability-aware anchor regis1 results\n")
    for path, vals in sorted(rows):
        w.write(
            f"mIoU={vals[0]:.4f} Base={vals[1]:.4f} Novel={vals[2]:.4f} "
            f"HM={vals[3]:.4f} mAcc={vals[4]:.4f} allAcc={vals[5]:.4f} :: {path}\n"
        )
print(f"parsed {len(rows)} result lines for {tag}")
PY
}

main() {
  : > "${SUMMARY}"
  log "start tag=${TAG}; ScanNet200 on GPU6; ScanNet++ on GPU7; regis1 only; reliability-aware anchor"
  run_one scannet200 6 &
  local pid200=$!
  echo "${pid200}" > "${PID_DIR}/scannet200_queue.pid"
  run_one scannetpp 7 &
  local pidpp=$!
  echo "${pidpp}" > "${PID_DIR}/scannetpp_queue.pid"

  local rc=0
  wait "${pid200}" || rc=1
  wait "${pidpp}" || rc=1
  parse_results
  log "finish tag=${TAG} rc=${rc}"
  return "${rc}"
}

main "$@"
