#!/usr/bin/env bash
set -u

TAG="${1:-v3j_classwise_bias_regis1_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_lphr_regis1.py"
LOG_DIR="${ROOT}/logs/v3j_classwise_bias"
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
    pat = re.compile(
        r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), "
        r"NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"
    )
    matches = pat.findall(text)
    if matches:
        m = matches[-1]
        print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]}")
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
    value = min(max(0.0, -margin) * scale, 2.0)
    bias.append(value)
json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(out_path)
PY
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local config="$3"
  local weight="$4"
  local base_save="$5"
  shift 5
  local scales=("$@")
  local diag_json="${LOG_DIR}/${dataset}_${TAG}.diag.json"
  local diag_out="${LOG_DIR}/${dataset}_gpu${gpu}_${TAG}.diag.out"

  log "diagnose launch dataset=${dataset} gpu=${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${DIAG}" \
    --config-file "${config}" \
    --weight "${weight}" \
    --output "${diag_json}" \
    --max-val-batches 80 \
    --num-worker 4 \
    --device cuda \
    > "${diag_out}" 2>&1
  local diag_rc=$?
  log "diagnose finish dataset=${dataset} gpu=${gpu} rc=${diag_rc}"
  if [[ "${diag_rc}" -ne 0 ]]; then
    echo "${dataset} diagnose rc=${diag_rc} :: ${diag_out}" >> "${SUMMARY}"
    return "${diag_rc}"
  fi

  local rc=0
  for scale in "${scales[@]}"; do
    local scale_tag
    scale_tag="$(echo "${scale}" | sed 's/-/m/g; s/+/p/g; s/\./p/g')"
    local bias_file="${LOG_DIR}/${dataset}_${TAG}_scale${scale_tag}.bias.json"
    local save_path="${base_save}_cwscale${scale_tag}"
    local out="${LOG_DIR}/${dataset}_gpu${gpu}_${TAG}.scale${scale_tag}.eval.out"
    make_bias_file "${diag_json}" "${scale}" "${bias_file}" >> "${SUP_LOG}" 2>&1
    log "eval launch dataset=${dataset} gpu=${gpu} scale=${scale} save_path=${save_path}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
      --config-file "${config}" \
      --num-gpus 1 \
      --options \
      save_path="${save_path}" \
      weight="${weight}" \
      eval_novel_logit_bias_file="${bias_file}" \
      test_pred_on_cpu=True \
      batch_size_test=1 \
      > "${out}" 2>&1
    local one_rc=$?
    log "eval finish dataset=${dataset} gpu=${gpu} scale=${scale} rc=${one_rc}"
    local result
    result="$(parse_result "${save_path}/test.log")"
    echo "${dataset} v3j_classwise_bias scale=${scale} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
    if [[ "${one_rc}" -ne 0 ]]; then
      rc="${one_rc}"
      break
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

log "start tag=${TAG}; eval-only class-wise support-margin bias on original v3J regis1 checkpoints"

SCALES=(0.25 0.50 0.75)

(
  run_dataset \
    scannet200 \
    6 \
    exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_attempt01_bs12_chunk32768/config.py \
    exp/scannet200/scannet200_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_attempt01_bs12_chunk32768/model/regis1_model_last.pth \
    exp/scannet200/scannet200_k5_v3j_classwise_bias_regis1_${TAG}_direct_bs12 \
    "${SCALES[@]}"
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_eval.pid"

(
  run_dataset \
    scannetpp \
    7 \
    exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_attempt01_bs12_chunk32768/config.py \
    exp/scannetpp/scannetpp_k5_rcpl_cqg_v3_base_singleton_guard_regis1_bs12_chunk32768_20260518_v3j_attempt01_bs12_chunk32768/model/regis1_model_last.pth \
    exp/scannetpp/scannetpp_k5_v3j_classwise_bias_regis1_${TAG}_direct_bs12 \
    "${SCALES[@]}"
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
