#!/usr/bin/env bash
set -u

TAG="${1:-evalbias_baseanchor_regis1_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="$ROOT/gfs-vl-rcpl-incremental-exp"
LOG_DIR="$ROOT/logs/evalbias_baseanchor"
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
if not matches:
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
else:
    m = matches[-1]
    print(
        f"mIoU={m[0]} Base={m[1]} Novel={m[2]} "
        f"HM={m[3]} mAcc={m[4]} allAcc={m[5]}"
    )
PY
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local config="$3"
  local weight="$4"
  local base_save="$5"
  local out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.eval.out"
  shift 5
  local biases=("$@")

  (
    rc=0
    for bias in "${biases[@]}"; do
      local bias_tag
      bias_tag="$(echo "$bias" | sed 's/-/m/g; s/+/p/g; s/\\./p/g')"
      local save_path="${base_save}_bias${bias_tag}"
      log "eval launch dataset=$dataset gpu=$gpu bias=$bias save_path=$save_path"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/test.py \
        --config-file "$config" \
        --num-gpus 1 \
        --options \
        save_path="$save_path" \
        weight="$weight" \
        eval_novel_logit_bias="$bias" \
        test_pred_on_cpu=True \
        batch_size_test=1 \
        > "$out.bias${bias_tag}" 2>&1
      one_rc=$?
      log "eval finish dataset=$dataset gpu=$gpu bias=$bias rc=$one_rc"
      result="$(parse_result "$save_path/test.log")"
      echo "$dataset bias=$bias test $result :: $save_path/test.log" >> "$SUMMARY"
      if [ "$one_rc" -ne 0 ]; then
        rc="$one_rc"
        break
      fi
    done
    exit "$rc"
  ) &
  echo $! > "$PID_DIR/${dataset}_eval.pid"
}

finish_with_status() {
  local rc="$1"
  echo "$rc" > "$DONE_MARK"
  log "done marker written rc=$rc path=$DONE_MARK"
  exit "$rc"
}

log "start tag=$TAG; eval-time novel branch bias diagnostic on BaseAnchor regis1 checkpoints"

BIASES=(0.05 0.10 0.15 0.20)

run_dataset \
  scannet200 \
  6 \
  configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_vlmdistill_baseanchor.py \
  exp/scannet200/scannet200_k5_vlmdistill_baseanchor_regis1_vlmdistill_baseanchor_regis1_gpu67_20260524_run1_direct_bs12/model/regis1_model_last.pth \
  exp/scannet200/scannet200_k5_evalbias_baseanchor_regis1_${TAG}_direct_bs12 \
  "${BIASES[@]}"
pid200=$(cat "$PID_DIR/scannet200_eval.pid")

run_dataset \
  scannetpp \
  7 \
  configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_vlmdistill_baseanchor.py \
  exp/scannetpp/scannetpp_k5_vlmdistill_baseanchor_regis1_vlmdistill_baseanchor_regis1_gpu67_20260524_run1_direct_bs12/model/regis1_model_last.pth \
  exp/scannetpp/scannetpp_k5_evalbias_baseanchor_regis1_${TAG}_direct_bs12 \
  "${BIASES[@]}"
pidpp=$(cat "$PID_DIR/scannetpp_eval.pid")

wait "$pid200"
rc200=$?
wait "$pidpp"
rcpp=$?

log "finish tag=$TAG rc200=$rc200 rcpp=$rcpp"
if [ "$rc200" -ne 0 ]; then
  finish_with_status "$rc200"
fi
finish_with_status "$rcpp"
