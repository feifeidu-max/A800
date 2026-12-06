#!/usr/bin/env bash
set -u

TAG="${1:-v3j_classwise_bias_regis245_scale050_gpu67_20260526_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_lphr_regis1.py"
LOG_DIR="${ROOT}/logs/v3j_classwise_bias_regis245_scale050"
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

make_bias_file() {
  local diag_json="$1"
  local scale="$2"
  local out_json="$3"
  "${PY}" - "$diag_json" "$scale" "$out_json" <<'PY'
import json
import sys

diag_path, scale, out_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
diag = json.load(open(diag_path, encoding="utf-8"))
bias = []
for row in diag["class_rows"]:
    margin = row.get("support_true_minus_base_margin")
    margin = 0.0 if margin is None else float(margin)
    bias.append(min(max(0.0, -margin) * scale, 2.0))
json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(out_path)
PY
}

run_one_split() {
  local dataset="$1"
  local gpu="$2"
  local split="$3"
  local scale="0.50"
  local scale_tag="0p50"
  local stem="${dataset}_k5_rcpl_cqg_v3_base_singleton_guard_${split}_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
  local config="exp/${dataset}/${stem}/config.py"
  local weight="exp/${dataset}/${stem}/model/${split}_model_last.pth"
  local base_save="exp/${dataset}/${dataset}_k5_v3j_classwise_bias_${split}_${TAG}_direct_bs12"
  local diag_json="${LOG_DIR}/${dataset}_${split}_${TAG}.diag.json"
  local diag_out="${LOG_DIR}/${dataset}_gpu${gpu}_${split}_${TAG}.diag.out"
  local bias_file="${LOG_DIR}/${dataset}_${split}_${TAG}_scale${scale_tag}.bias.json"
  local save_path="${base_save}_cwscale${scale_tag}"
  local eval_out="${LOG_DIR}/${dataset}_gpu${gpu}_${split}_${TAG}.scale${scale_tag}.eval.out"

  if [[ ! -f "${config}" || ! -f "${weight}" ]]; then
    echo "${dataset} ${split} missing config_or_weight config=${config} weight=${weight}" >> "${SUMMARY}"
    return 1
  fi

  log "diagnose launch dataset=${dataset} split=${split} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${DIAG}" \
    --config-file "${config}" \
    --weight "${weight}" \
    --output "${diag_json}" \
    --regis-key "${split}" \
    --max-val-batches 80 \
    --num-worker 4 \
    --device cuda \
    > "${diag_out}" 2>&1
  local diag_rc=$?
  log "diagnose finish dataset=${dataset} split=${split} gpu=${gpu} rc=${diag_rc}"
  if [[ "${diag_rc}" -ne 0 ]]; then
    echo "${dataset} ${split} diagnose rc=${diag_rc} :: ${diag_out}" >> "${SUMMARY}"
    return "${diag_rc}"
  fi

  make_bias_file "${diag_json}" "${scale}" "${bias_file}" >> "${SUP_LOG}" 2>&1
  log "eval launch dataset=${dataset} split=${split} gpu=${gpu} scale=${scale} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    weight="${weight}" \
    eval_novel_logit_bias_file="${bias_file}" \
    test_pred_on_cpu=True \
    batch_size_test=1 \
    > "${eval_out}" 2>&1
  local eval_rc=$?
  log "eval finish dataset=${dataset} split=${split} gpu=${gpu} scale=${scale} rc=${eval_rc}"
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${split} v3j_classwise_bias_scale050 test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local rc=0
  for split in regis2 regis4 regis5; do
    run_one_split "${dataset}" "${gpu}" "${split}"
    rc=$?
    if [[ "${rc}" -ne 0 ]]; then
      return "${rc}"
    fi
  done
  return 0
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; eval-only v3J class-wise support-margin bias scale=0.50 on regis2/4/5"

(
  run_dataset scannet200 6
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_eval.pid"

(
  run_dataset scannetpp 7
) &
pidpp=$!
echo "${pidpp}" > "${PID_DIR}/scannetpp_eval.pid"

wait "${pid200}"
rc200=$?
wait "${pidpp}"
rcpp=$?

log "finish tag=${TAG} rc200=${rc200} rcpp=${rcpp}"
if [[ "${rc200}" -ne 0 ]]; then
  finish_with_status "${rc200}"
fi
finish_with_status "${rcpp}"
