#!/usr/bin/env bash
# Resume S0-H / S0-H-on after transient OOM, with a reduced training point budget
# (SphereCrop point_max 102400->65536, train-only) to coexist with ~25-28GB foreign jobs.
# True resume via train.sh -r true (reads EXP_DIR/config.py + model/model_last.pth).
set -u
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
ARM="${1:?arm: s0h|s0hon}"
GPU="${2:?gpu}"                                        # 0/1
[ "${GPU}" -le 2 ] || { echo "gpu must be 0-2" >&2; exit 2; }

case "$ARM" in
  s0h) EXP="s0h_formal_regis1_scannet200_k5_aioff_20260819";;
  s0hon) EXP="s0hon_formal_regis1_scannet200_k5_20260819";;
  *) echo "unknown arm" >&2; exit 2;;
esac
REPO="$ROOT/HOP3D"
EXP_DIR="$REPO/exp/scannet200/${EXP}"
LOG="$ROOT/logs/${EXP}/${EXP}.train_resume1.out"
PID_FILE="$ROOT/logs/${EXP}/${EXP}.pid_resume1"

mkdir -p "$ROOT/logs/${EXP}"
cd "$REPO"
# 1) training-only point budget reduction (test crop untouched)
sed -i "s/point_max=102400, mode='random'/point_max=65536, mode='random'/" "$EXP_DIR/config.py"
# 2) expose model_last for train.sh resume
cp -f "$EXP_DIR/model/regis1_model_last.pth" "$EXP_DIR/model/model_last.pth"
# 3) launch resume
CMD=(bash -lc "CUDA_VISIBLE_DEVICES=${GPU} sh scripts/train.sh -p ${PY} -d scannet200 -c dummy -n ${EXP} -g 1 -r true")
setsid nohup "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
PID="$!"
echo "$PID" > "$PID_FILE"
echo "resume-launched ${EXP} gpu=${GPU} pid=${PID} log=${LOG}"