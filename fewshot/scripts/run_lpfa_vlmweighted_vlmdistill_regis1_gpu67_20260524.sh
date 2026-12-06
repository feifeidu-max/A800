#!/usr/bin/env bash
set -u

TAG="${1:-lpfa_vlmweighted_vlmdistill_regis1_gpu67_20260524_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="$ROOT/gfs-vl-rcpl-incremental-exp"
LOG_DIR="$ROOT/logs/lpfa_vlmweighted_vlmdistill"
PID_DIR="$LOG_DIR/pids_${TAG}"
PYTHON="/duqifei/duqifei/.conda/envs/pointcept/bin/python"

mkdir -p "$LOG_DIR" "$PID_DIR"
cd "$REPO" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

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
    raise SystemExit(0)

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

run_one() {
  local dataset="$1"
  local gpu="$2"
  local config="$3"
  local backbone="$4"
  local save_path="$5"
  local train_out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.train.out"
  local eval_out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.eval.out"

  log "train launch dataset=$dataset gpu=$gpu save_path=$save_path"
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/train.py \
      --config-file "$config" \
      --num-gpus 1 \
      --options \
      save_path="$save_path" \
      backbone_weight="$backbone" \
      regis_train_list=[regis1] \
      lpfa_align_weight=0.01 \
      lpfa_max_points=8192 \
      lpfa_vlm_sim_floor=0.6 \
      lpfa_vlm_sim_ceiling=0.9 \
      lpfa_vlm_min_weight=0.05 \
      vlm_distill_weight=0.01 \
      vlm_distill_target=novel \
      vlm_distill_max_points=8192 \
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
    if [ "$train_rc" -ne 0 ]; then
      echo "$dataset train rc=$train_rc :: $train_out" >> "$SUMMARY"
      exit "$train_rc"
    fi

    log "eval launch dataset=$dataset gpu=$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/test.py \
      --config-file "$config" \
      --num-gpus 1 \
      --options \
      save_path="$save_path" \
      weight="$save_path/model/regis1_model_last.pth" \
      test_pred_on_cpu=True \
      batch_size_test=1 \
      > "$eval_out" 2>&1
    eval_rc=$?
    log "eval finish dataset=$dataset gpu=$gpu rc=$eval_rc"

    result=$(parse_result "$save_path/test.log")
    echo "$dataset test $result :: $save_path/test.log" >> "$SUMMARY"
    train_result=$(parse_result "$save_path/train.log")
    echo "$dataset train $train_result :: $save_path/train.log" >> "$SUMMARY"
    exit "$eval_rc"
  ) &
  echo $! > "$PID_DIR/${dataset}_queue.pid"
}

finish_with_status() {
  local rc="$1"
  echo "$rc" > "$DONE_MARK"
  log "done marker written rc=$rc path=$DONE_MARK"
  exit "$rc"
}

log "start tag=$TAG; VLM-weighted LPFA + VLM dense distill regis1; ScanNet200 GPU6; ScanNet++ GPU7"

D200="exp/scannet200/scannet200_k5_lpfa_vlmweighted_vlmdistill_regis1_${TAG}_direct_bs12"
DPP="exp/scannetpp/scannetpp_k5_lpfa_vlmweighted_vlmdistill_regis1_${TAG}_direct_bs12"

run_one \
  scannet200 \
  6 \
  configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_lpfa_vlmweighted_vlmdistill.py \
  /duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth \
  "$D200"
pid200=$(cat "$PID_DIR/scannet200_queue.pid")

run_one \
  scannetpp \
  7 \
  configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_lpfa_vlmweighted_vlmdistill.py \
  /duqifei/duqifei/fewshot/exp/scannetpp/ptv3_bk/model/model_best.pth \
  "$DPP"
pidpp=$(cat "$PID_DIR/scannetpp_queue.pid")

echo "$pid200" > "$PID_DIR/scannet200_train.pid"
echo "$pidpp" > "$PID_DIR/scannetpp_train.pid"

wait "$pid200"
rc200=$?
wait "$pidpp"
rcpp=$?

log "finish tag=$TAG rc200=$rc200 rcpp=$rcpp"
if [ "$rc200" -ne 0 ]; then
  finish_with_status "$rc200"
fi
finish_with_status "$rcpp"
