#!/usr/bin/env bash
# Generic formal-cell launcher for the dual-teacher / HOP3D plan.
# Usage: run_formal_cell_generic.sh <arm> <regis> <gpu>
#   arm  : s0h | s0hon | s0g        (base config resolved below)
#   regis: 1..5
#   gpu  : 0..2 (project rule)
# Writes a per-cell config overriding regis_train_list, then launches.
set -u
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
ARM="${1:?arm}"; REGIS="${2:?regis}"; GPU="${3:-0}"
[ "$GPU" -le 2 ] || { echo "GPU must be 0-2" >&2; exit 2; }

case "$ARM" in
  s0h)  REPO="$ROOT/HOP3D"; BASE="s0h_formal_regis1_scannet200_k5_aioff_20260819";;
  s0hon)REPO="$ROOT/HOP3D"; BASE="s0hon_formal_regis1_scannet200_k5_20260819";;
  s0g)  REPO="$ROOT/gfs-vl-official"; BASE="s0g_formal_regis1_scannet200_k5_aioff_20260819";;
  *) echo "unknown arm $ARM" >&2; exit 2;;
esac

CFG_NAME="${ARM}_formal_regis${REGIS}_scannet200_k5_20260819"
RUN_ID="${CFG_NAME}"
EXP_NAME="${RUN_ID}"
LOG_DIR="$ROOT/logs/${RUN_ID}"
LOG="$LOG_DIR/${RUN_ID}.train.out"
PID_FILE="$LOG_DIR/${RUN_ID}.pid"
mkdir -p "$LOG_DIR"
[ -e "$PID_FILE" ] && { echo "refusing rerun ${RUN_ID}" >&2; exit 2; }

# write per-cell config (override regis_train_list)
CFG_PATH="$REPO/configs/scannet200/${CFG_NAME}.py"
cat > "$CFG_PATH" <<EOF
# auto-generated $CFG_NAME
_base_ = ["${BASE}.py"]
regis_train_list = ["regis${REGIS}"]
EOF

cd "$REPO"
if [ "$ARM" = "s0g" ]; then
  export PYTHONPATH="$REPO:${PYTHONPATH:-}"
  export CUDA_VISIBLE_DEVICES="$GPU"
  CMD=("$PY" tools/train.py --config-file "configs/scannet200/${CFG_NAME}.py" --num-gpus 1
       --options save_path="exp/scannet200/${EXP_NAME}" batch_size_val=1 batch_size_test=1 num_worker=4)
else
  CMD=(bash -lc "CUDA_VISIBLE_DEVICES=${GPU} sh scripts/train.sh -p ${PY} -d scannet200 -c ${CFG_NAME} -n ${EXP_NAME} -g 1")
fi
setsid nohup "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
PID="$!"
echo "$PID" > "$PID_FILE"
echo "launched ${RUN_ID} pid=${PID} gpu=${GPU} -> ${LOG}"