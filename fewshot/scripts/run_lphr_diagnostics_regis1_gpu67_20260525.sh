#!/usr/bin/env bash
set -u

TAG="${1:-lphr_diagnostics_regis1_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="$ROOT/gfs-vl-rcpl-incremental-exp"
LOG_DIR="$ROOT/logs/lphr_diagnostics"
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

summarize_json() {
  local label="$1"
  local json_path="$2"
  "$PYTHON" - "$label" "$json_path" <<'PY'
import json
import sys

label, path = sys.argv[1], sys.argv[2]
data = json.load(open(path, encoding="utf-8"))
head = data.get("head_norm", {})
support = data.get("support_summary", {})
val = data.get("val_logit_summary", {})
low = data.get("low_iou_rows", [])[:5]

print(
    f"{label} "
    f"base_norm={head.get('base_mean'):.4f} "
    f"novel_norm={head.get('novel_mean'):.4f} "
    f"cos={support.get('head_support_cosine_mean'):.4f} "
    f"support_margin={support.get('support_margin_mean'):.4f} "
    f"val_margin={val.get('novel_minus_base_margin_mean'):.4f} "
    f"base_win={val.get('base_win_ratio'):.4f} "
    f"novel_win={val.get('novel_win_ratio'):.4f}"
)
for row in low:
    print(
        f"  low class={row.get('name')} "
        f"iou={row.get('iou')} "
        f"support={row.get('support_points')} "
        f"cos={row.get('head_support_cosine')} "
        f"support_margin={row.get('support_true_minus_base_margin')}"
    )
PY
}

run_diag() {
  local dataset="$1"
  local gpu="$2"
  local method="$3"
  local save_path="$4"
  local out_json="$LOG_DIR/${dataset}_${method}_${TAG}.json"
  local out_log="$LOG_DIR/${dataset}_${method}_${TAG}.out"
  local cfg="$save_path/config.py"
  local weight="$save_path/model/regis1_model_last.pth"

  if [[ ! -f "$cfg" || ! -f "$weight" ]]; then
    log "skip missing dataset=$dataset method=$method cfg=$cfg weight=$weight"
    echo "$dataset $method missing cfg/weight" >> "$SUMMARY"
    return 1
  fi

  log "diagnose launch dataset=$dataset gpu=$gpu method=$method"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$DIAG" \
    --config-file "$cfg" \
    --weight "$weight" \
    --output "$out_json" \
    --max-val-batches 80 \
    --num-worker 4 \
    --device cuda \
    > "$out_log" 2>&1
  rc=$?
  log "diagnose finish dataset=$dataset gpu=$gpu method=$method rc=$rc"
  if [[ "$rc" -ne 0 ]]; then
    echo "$dataset $method rc=$rc :: $out_log" >> "$SUMMARY"
    return "$rc"
  fi
  summarize_json "$dataset $method" "$out_json" >> "$SUMMARY"
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local rc=0

  run_diag "$dataset" "$gpu" baseanchor \
    "exp/${dataset}/${dataset}_k5_vlmdistill_baseanchor_regis1_vlmdistill_baseanchor_regis1_gpu67_20260524_run1_direct_bs12" || rc=1

  run_diag "$dataset" "$gpu" lpfa_nohead \
    "exp/${dataset}/${dataset}_k5_lpfa_nohead_regis1_lpfa_nohead_regis1_gpu67_20260523_run1_direct_bs12" || rc=1

  run_diag "$dataset" "$gpu" lpfa_vlmdistill \
    "exp/${dataset}/${dataset}_k5_lpfa_vlmdistill_regis1_lpfa_vlmdistill_regis1_gpu67_20260524_run1_direct_bs12" || rc=1

  return "$rc"
}

finish_with_status() {
  local rc="$1"
  echo "$rc" > "$DONE_MARK"
  log "done marker written rc=$rc path=$DONE_MARK"
  exit "$rc"
}

log "start tag=$TAG; diagnostic only; ScanNet200 GPU6; ScanNet++ GPU7"

(
  run_dataset scannet200 6
) &
pid200=$!
echo "$pid200" > "$PID_DIR/scannet200_diag.pid"

(
  run_dataset scannetpp 7
) &
pidpp=$!
echo "$pidpp" > "$PID_DIR/scannetpp_diag.pid"

wait "$pid200"
rc200=$?
wait "$pidpp"
rcpp=$?

log "finish tag=$TAG rc200=$rc200 rcpp=$rcpp"
if [[ "$rc200" -ne 0 ]]; then
  finish_with_status "$rc200"
fi
finish_with_status "$rcpp"
