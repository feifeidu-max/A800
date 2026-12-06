#!/usr/bin/env bash
set -u

TAG="${1:-baseanchor_regis3_classwise_highscale_gpu67_20260525_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="$ROOT/gfs-vl-rcpl-incremental-exp"
LOG_DIR="$ROOT/logs/baseanchor_regis3_classwise_highscale"
PID_DIR="$LOG_DIR/pids_${TAG}"
PYTHON="/duqifei/duqifei/.conda/envs/pointcept/bin/python"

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
  local scale="$2"
  local out_json="$3"
  "$PYTHON" - "$diag_json" "$scale" "$out_json" <<'PY'
import json
import sys

diag_path, scale, out_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
diag = json.load(open(diag_path, encoding="utf-8"))
bias = []
for row in diag["class_rows"]:
    margin = float(row.get("support_true_minus_base_margin") or 0.0)
    bias.append(min(max(0.0, -margin) * scale, 2.0))
json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(out_path)
PY
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local src_save="exp/${dataset}/${dataset}_k5_baseanchor_classwise_regis3_baseanchor_classwise_regis3_gpu67_20260525_run1_direct_bs12"
  local cfg="$src_save/config.py"
  local weight="$src_save/model/regis3_model_last.pth"
  local diag_json="$ROOT/logs/baseanchor_classwise_regis3/${dataset}_baseanchor_classwise_regis3_gpu67_20260525_run1.diag.json"
  local rc=0

  if [[ ! -f "$cfg" || ! -f "$weight" || ! -f "$diag_json" ]]; then
    log "missing dataset=$dataset cfg=$cfg weight=$weight diag=$diag_json"
    echo "$dataset missing cfg/weight/diag" >> "$SUMMARY"
    return 1
  fi

  for scale in 0.75 1.00 1.25; do
    scale_tag="$(echo "$scale" | sed 's/-/m/g; s/+/p/g; s/\\./p/g')"
    bias_file="$LOG_DIR/${dataset}_${TAG}_scale${scale_tag}.bias.json"
    make_bias_file "$diag_json" "$scale" "$bias_file" >> "$SUP_LOG" 2>&1
    save_path="${src_save}_cwscale${scale_tag}_extra"
    out="$LOG_DIR/${dataset}_gpu${gpu}_${TAG}.scale${scale_tag}.eval.out"
    log "eval launch dataset=$dataset gpu=$gpu scale=$scale save_path=$save_path"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/test.py \
      --config-file "$cfg" \
      --num-gpus 1 \
      --options \
      save_path="$save_path" \
      weight="$weight" \
      eval_novel_logit_bias_file="$bias_file" \
      test_pred_on_cpu=True \
      batch_size_test=1 \
      > "$out" 2>&1
    one_rc=$?
    log "eval finish dataset=$dataset gpu=$gpu scale=$scale rc=$one_rc"
    result="$(parse_result "$save_path/test.log")"
    echo "$dataset scale=$scale test $result :: $save_path/test.log" >> "$SUMMARY"
    if [[ "$one_rc" -ne 0 ]]; then
      rc="$one_rc"
      break
    fi
  done
  return "$rc"
}

finish_with_status() {
  local rc="$1"
  echo "$rc" > "$DONE_MARK"
  log "done marker written rc=$rc path=$DONE_MARK"
  exit "$rc"
}

log "start tag=$TAG; eval-only high-scale class-wise calibration on BaseAnchor regis3"

(
  run_dataset scannet200 6
) &
pid200=$!
echo "$pid200" > "$PID_DIR/scannet200_eval.pid"

(
  run_dataset scannetpp 7
) &
pidpp=$!
echo "$pidpp" > "$PID_DIR/scannetpp_eval.pid"

wait "$pid200"
rc200=$?
wait "$pidpp"
rcpp=$?

log "finish tag=$TAG rc200=$rc200 rcpp=$rcpp"
if [[ "$rc200" -ne 0 ]]; then
  finish_with_status "$rc200"
fi
finish_with_status "$rcpp"
