#!/usr/bin/env bash
# 基线 cell 启动器（勘误后·2026-08-20）：s0h_baseline(HOP3D,原生AI开) / s0g_baseline(GFS-VL,原生AI开)
# 用法：run_baseline_cell.sh <family> <regis> <gpu>
set -u
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
FAM="${1:?family: s0h_baseline|s0g_baseline}"
REGIS="${2:?regis}"
GPU="${3:-0}"
[ "$GPU" -le 2 ] || { echo "gpu must be 0-2" >&2; exit 2; }

case "$FAM" in
  s0h_baseline) REPO="$ROOT/HOP3D"; BASE="s0h_baseline_base_20260820";;
  s0g_baseline) REPO="$ROOT/gfs-vl-official"; BASE="s0g_baseline_base_20260820";;
  *) echo "unknown family $FAM" >&2; exit 2;;
esac

CFG_NAME="${FAM}_regis${REGIS}_20260820"
RUN_ID="${CFG_NAME}"
EXP_NAME="${RUN_ID}"
LOG_DIR="$ROOT/logs/${RUN_ID}"; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/${RUN_ID}.train.out"
PID_FILE="$LOG_DIR/${RUN_ID}.pid"
[ -e "$PID_FILE" ] && { echo "refusing rerun ${RUN_ID}" >&2; exit 2; }

# config: base + regis_train_list = [regisN]
cat > "$REPO/configs/scannet200/${CFG_NAME}.py" <<EOF
# auto-generated ${CFG_NAME} (勘误后 2026-08-20)
_base_ = ["${BASE}.py"]
regis_train_list = ["regis${REGIS}"]
EOF

cd "$REPO"
if [ "$FAM" = "s0g_baseline" ]; then
  export PYTHONPATH="$REPO:${PYTHONPATH:-}"; export CUDA_VISIBLE_DEVICES="$GPU"
  CMD=("$PY" tools/train.py --config-file "configs/scannet200/${CFG_NAME}.py" --num-gpus 1
       --options save_path="exp/scannet200/${EXP_NAME}" batch_size_val=1 batch_size_test=1 num_worker=4)
else
  CMD=(bash -lc "CUDA_VISIBLE_DEVICES=${GPU} sh scripts/train.sh -p ${PY} -d scannet200 -c ${CFG_NAME} -n ${EXP_NAME} -g 1")
fi
setsid nohup "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
PID="$!"; echo "$PID" > "$PID_FILE"
echo "launched ${RUN_ID} pid=${PID} gpu=${GPU} log=${LOG}"