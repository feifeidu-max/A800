#!/usr/bin/env bash
set -u

TAG="${1:-baseanchor_classwise_regis3_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="$ROOT/gfs-vl-rcpl-incremental-exp"
LOG_DIR="$ROOT/logs/baseanchor_classwise_regis3"
PID_DIR="$LOG_DIR/pids_${TAG}"
PYTHON="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="$ROOT/scripts/diagnose_lphr_regis1.py"

mkdir -p "$LOG_DIR" "$PID_DIR"
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

SUMMARY="$LOG_DIR/summary_${TAG}.txt"
SUP_LOG="$LOG_DIR/supervisor_${TAG}.out"
DONE_MARK="$LOG_DIR/done_${TAG}.status"
: > "$SUMMARY"
: > "$SUP_LOG"
rm -f "$DONE_MARK"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$SUP_LOG"
}

parse_result() {
  local logfile="$1"
  "$PYTHON" - "$logfile" <<'PY'
import re
import sys

text = open(sys.argv[1], errors="ignore").read()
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
  local out_json="$2"
  "$PYTHON" - "$diag_json" "$out_json" <<'PY'
import json
import sys

diag_path, out_path = sys.argv[1], sys.argv[2]
diag = json.load(open(diag_path, encoding="utf-8"))
bias = []
for row in diag["class_rows"]:
    margin = float(row.get("support_true_minus_base_margin") or 0.0)
    bias.append(min(max(0.0, -margin) * 0.50, 2.0))
json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(out_path)
PY
}

run_one() {
  local dataset="$1"
  local gpu="$2"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5_vlmdistill_baseanchor.py"
  local backbone="$ROOT/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k5_baseanchor_classwise_regis3_${TAG}_direct_bs12"
  local train_out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.train.out"
  local eval_out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.eval.out"
  local cw_out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.cw_eval.out"
  local ckpt="$save_path/model/regis3_model_last.pth"
  local diag_json="$LOG_DIR/${dataset}_${TAG}.diag.json"
  local diag_out="$LOG_DIR/${dataset}_${TAG}.diag.out"
  local bias_file="$LOG_DIR/${dataset}_${TAG}.bias.json"
  local cw_save="${save_path}_cwscale0.50"

  log "train launch dataset=$dataset gpu=$gpu save_path=$save_path"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/train.py \
    --config-file "$config" \
    --num-gpus 1 \
    --options \
    save_path="$save_path" \
    backbone_weight="$backbone" \
    regis_train_list=[regis3] \
    vlm_distill_weight=0.01 \
    vlm_distill_target=novel \
    vlm_distill_max_points=8192 \
    vlmd_base_anchor_weight=0.01 \
    batch_size=12 \
    num_worker=8 \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    > "$train_out" 2>&1
  train_rc=$?
  log "train finish dataset=$dataset gpu=$gpu rc=$train_rc"
  if [[ "$train_rc" -ne 0 ]]; then
    echo "$dataset train rc=$train_rc :: $train_out" >> "$SUMMARY"
    return "$train_rc"
  fi

  if [[ ! -f "$ckpt" ]]; then
    log "missing ckpt dataset=$dataset ckpt=$ckpt"
    echo "$dataset missing ckpt=$ckpt" >> "$SUMMARY"
    return 1
  fi

  log "eval launch dataset=$dataset gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/test.py \
    --config-file "$save_path/config.py" \
    --num-gpus 1 \
    --options \
    save_path="$save_path" \
    weight="$ckpt" \
    test_pred_on_cpu=True \
    batch_size_test=1 \
    > "$eval_out" 2>&1
  eval_rc=$?
  log "eval finish dataset=$dataset gpu=$gpu rc=$eval_rc"
  result="$(parse_result "$save_path/test.log")"
  echo "$dataset baseanchor_regis3 test $result :: $save_path/test.log" >> "$SUMMARY"
  if [[ "$eval_rc" -ne 0 ]]; then
    return "$eval_rc"
  fi

  log "diagnose launch dataset=$dataset gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$DIAG" \
    --config-file "$save_path/config.py" \
    --weight "$ckpt" \
    --output "$diag_json" \
    --max-val-batches 80 \
    --num-worker 4 \
    --device cuda \
    > "$diag_out" 2>&1
  diag_rc=$?
  log "diagnose finish dataset=$dataset gpu=$gpu rc=$diag_rc"
  if [[ "$diag_rc" -ne 0 ]]; then
    echo "$dataset diagnose rc=$diag_rc :: $diag_out" >> "$SUMMARY"
    return "$diag_rc"
  fi

  make_bias_file "$diag_json" "$bias_file" >> "$SUP_LOG" 2>&1
  log "classwise eval launch dataset=$dataset gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/test.py \
    --config-file "$save_path/config.py" \
    --num-gpus 1 \
    --options \
    save_path="$cw_save" \
    weight="$ckpt" \
    eval_novel_logit_bias_file="$bias_file" \
    test_pred_on_cpu=True \
    batch_size_test=1 \
    > "$cw_out" 2>&1
  cw_rc=$?
  log "classwise eval finish dataset=$dataset gpu=$gpu rc=$cw_rc"
  cw_result="$(parse_result "$cw_save/test.log")"
  echo "$dataset classwise_scale0.50 test $cw_result :: $cw_save/test.log" >> "$SUMMARY"
  return "$cw_rc"
}

finish_with_status() {
  local rc="$1"
  echo "$rc" > "$DONE_MARK"
  log "done marker written rc=$rc path=$DONE_MARK"
  exit "$rc"
}

log "start tag=$TAG; BaseAnchor w=0.01 regis3 + support-margin class-wise calibration scale=0.50"

(
  run_one scannet200 6
) &
pid200=$!
echo "$pid200" > "$PID_DIR/scannet200_queue.pid"

(
  run_one scannetpp 7
) &
pidpp=$!
echo "$pidpp" > "$PID_DIR/scannetpp_queue.pid"

wait "$pid200"
rc200=$?
wait "$pidpp"
rcpp=$?

log "finish tag=$TAG rc200=$rc200 rcpp=$rcpp"
if [[ "$rc200" -ne 0 ]]; then
  finish_with_status "$rc200"
fi
finish_with_status "$rcpp"
