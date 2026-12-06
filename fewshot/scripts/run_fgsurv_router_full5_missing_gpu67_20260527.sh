#!/usr/bin/env bash
set -u

TAG="${1:-fgsurv_router_full5_missing_gpu67_20260527_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/fgsurv_router_full5_missing"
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
patterns = [
    re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"),
    re.compile(r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"),
]
for pat in patterns:
    matches = pat.findall(text)
    if matches:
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

build_weights() {
  log "build recoverable hardclass weights for fgsurv router full5 missing splits"
  "${PY}" scripts/build_nbmix_recoverable_hardclass_weights.py \
    --dataset scannet200 \
    --diag-json "${ROOT}/logs/ps_ai_diag_regis13/ps_ai_diag_scannet200_regis1_regis3_ps_ai_diag_regis13_gpu67_20260526_run1.json" \
    --test-logs \
      exp/scannet200/scannet200_k5_original_regis1_gfsvl_original_regis1_gpu67_20260525_run1_direct_bs12/test.log \
      exp/scannet200/scannet200_k5_original_regis3_gfsvl_original_vs_ps055_regis3_gpu67_20260525_run1_direct_bs12/test.log \
    --output data/nbmix_hardclass/scannet200_recoverable_hardclass_weights.json \
    >> "${SUP_LOG}" 2>&1
  local rc200=$?
  "${PY}" scripts/build_nbmix_recoverable_hardclass_weights.py \
    --dataset scannetpp \
    --diag-json "${ROOT}/logs/ps_ai_diag_regis13/ps_ai_diag_scannetpp_regis1_regis3_ps_ai_diag_regis13_gpu67_20260526_run1.json" \
    --test-logs \
      exp/scannetpp/scannetpp_k5_original_regis1_gfsvl_original_regis1_gpu67_20260525_run1_direct_bs12/test.log \
      exp/scannetpp/scannetpp_k5_original_regis3_gfsvl_original_vs_ps055_regis3_gpu67_20260525_run1_direct_bs12/test.log \
    --output data/nbmix_hardclass/scannetpp_recoverable_hardclass_weights.json \
    >> "${SUP_LOG}" 2>&1
  local rcpp=$?
  if [[ "${rc200}" -ne 0 || "${rcpp}" -ne 0 ]]; then
    log "weight build failed rc200=${rc200} rcpp=${rcpp}"
    return 1
  fi
  return 0
}

FG_SURV_THRESHOLD="${FG_SURV_THRESHOLD:-0.30}"

method_for_split() {
  local dataset="$1"
  local split="$2"
  local diag="${ROOT}/logs/nbmix_diagnostics/diag_${dataset}_${split}_fgtight_s32_20260527.json"
  if [[ ! -f "${diag}" ]]; then
    log "missing foreground survival diagnosis: ${diag}"
    return 1
  fi
  "${PY}" - "${diag}" "${FG_SURV_THRESHOLD}" <<'PY'
import json
import sys

diag_path, threshold = sys.argv[1], float(sys.argv[2])
payload = json.load(open(diag_path, encoding="utf-8"))
survival = float(payload["summary"]["post_fg_survival_ratio"]["mean"])
print("nbmix_fgtight" if survival >= threshold else "nbmix_fgtight_halo")
PY
}

config_for_method() {
  local dataset="$1"
  local method="$2"
  if [[ "${method}" == "nbmix_fgtight" ]]; then
    echo "configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_fgtight.py"
  elif [[ "${method}" == "nbmix_fgtight_halo" ]]; then
    echo "configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_fgtight_halo.py"
  else
    log "unknown method=${method}"
    return 1
  fi
}

run_one() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local method
  local config
  method="$(method_for_split "${dataset}" "${split}")" || return 1
  config="$(config_for_method "${dataset}" "${method}")" || return 1
  local diag="${ROOT}/logs/nbmix_diagnostics/diag_${dataset}_${split}_fgtight_s32_20260527.json"
  local survival
  survival="$("${PY}" - "${diag}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
print("{:.4f}".format(float(payload["summary"]["post_fg_survival_ratio"]["mean"])))
PY
)"
  local route_method="fgsurv_router_${method}"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k5_${route_method}_${split}_${TAG}_direct_bs12"
  local train_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${route_method}_${TAG}.train.out"
  local eval_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${route_method}_${TAG}.eval.out"
  local ckpt="${save_path}/model/${split}_model_last.pth"

  log "train launch dataset=${dataset} split=${split} method=${method} survival=${survival} threshold=${FG_SURV_THRESHOLD} gpu=${gpu} bs=12 save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list=["${split}"] \
    batch_size=12 \
    num_worker=8 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "${train_out}" 2>&1
  local train_rc=$?
  log "train finish dataset=${dataset} split=${split} method=${method} gpu=${gpu} rc=${train_rc}"
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "${dataset} ${method} ${split} train rc=${train_rc} :: ${train_out}" >> "${SUMMARY}"
    return "${train_rc}"
  fi

  if [[ ! -f "${ckpt}" ]]; then
    echo "${dataset} ${method} ${split} missing ckpt=${ckpt}" >> "${SUMMARY}"
    return 1
  fi

  log "eval launch dataset=${dataset} split=${split} method=${method} gpu=${gpu}"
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
  log "eval finish dataset=${dataset} split=${split} method=${method} gpu=${gpu} rc=${eval_rc}"
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${method} ${split} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

wait_batch() {
  local rc=0
  local pid
  for pid in "$@"; do
    wait "${pid}"
    local cur=$?
    if [[ "${cur}" -ne 0 && "${rc}" -eq 0 ]]; then
      rc="${cur}"
    fi
  done
  return "${rc}"
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

build_weights || finish_with_status 1
log "start tag=${TAG}; foreground-survival router threshold=${FG_SURV_THRESHOLD}; selection uses diag JSON only, not dataset identity; bs=12 fixed"
log "batch1: GPU6=scannet200/scannetpp regis2, GPU7=scannet200/scannetpp regis4"

(
  run_one scannet200 regis2 6
) &
pid200r2=$!
echo "${pid200r2}" > "${PID_DIR}/scannet200_regis2_gpu6.pid"

(
  run_one scannetpp regis2 6
) &
pidppr2=$!
echo "${pidppr2}" > "${PID_DIR}/scannetpp_regis2_gpu6.pid"

(
  run_one scannet200 regis4 7
) &
pid200r4=$!
echo "${pid200r4}" > "${PID_DIR}/scannet200_regis4_gpu7.pid"

(
  run_one scannetpp regis4 7
) &
pidppr4=$!
echo "${pidppr4}" > "${PID_DIR}/scannetpp_regis4_gpu7.pid"

wait_batch "${pid200r2}" "${pidppr2}" "${pid200r4}" "${pidppr4}"
rc=$?
if [[ "${rc}" -ne 0 ]]; then
  log "batch1 failed rc=${rc}; skip batch2"
  finish_with_status "${rc}"
fi

log "batch2: GPU6=scannet200/scannetpp regis5 mixed pair"
(
  run_one scannet200 regis5 6
) &
pid200r5=$!
echo "${pid200r5}" > "${PID_DIR}/scannet200_regis5_gpu6.pid"

(
  run_one scannetpp regis5 6
) &
pidppr5=$!
echo "${pidppr5}" > "${PID_DIR}/scannetpp_regis5_gpu6.pid"

wait_batch "${pid200r5}" "${pidppr5}"
rc=$?
log "finish tag=${TAG} rc=${rc}"
finish_with_status "${rc}"
