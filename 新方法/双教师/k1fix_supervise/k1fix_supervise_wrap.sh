#!/usr/bin/env bash
# k1fix_supervise_wrap.sh <regisN> <gpu>
# One blocking-supervise terminal per fold: re-enters on rc=42 (budget) / rc=255 (SSH drop),
# FINAL exit only on 0 (fold done) / 1 (training died) / 2 (frozen).
set -u

FOLD="${1:?usage: k1fix_supervise_wrap.sh <regisN> <gpu> [logfile_name]}"
GPU="${2:?usage: k1fix_supervise_wrap.sh <regisN> <gpu> [logfile_name]}"
LOGNAME="${3:-train_${FOLD}.log}"

D="C:/Ai/a800/新方法/双教师/k1fix_supervise"
export SUPV_SSH_HOST=a800
export SUPV_PROBE=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/e6_status_probe_v1.sh

R=/duqifei/duqifei/fewshot/HOP3D
PIDF="$R/dual_teacher_v4/launch_logs_k1fix/train_${FOLD}.pid"
LOGF="$R/dual_teacher_v4/launch_logs_k1fix/${LOGNAME}"
EXPD="$R/exp/scannet200/dualteach_f2_anchor_v2a12_k1_${FOLD}_k1calib_20260920"

ITER=0
while true; do
  ITER=$((ITER+1))
  echo "[WRAPPER] ===== ${FOLD} round $ITER start $(date) ====="
  bash "$D/train_supervise_v2_local.sh" \
    --track "${FOLD}:${GPU}:${PIDF}:${LOGF}:${EXPD}" \
    --poll 60 --max-runtime 3600 --stall-min 45 --dead-confirm 10
  rc=$?
  echo "[WRAPPER] ${FOLD} round $ITER rc=$rc $(date)"
  if [ "$rc" -eq 42 ] || [ "$rc" -eq 255 ]; then
    echo "[WRAPPER] re-entering (rc=$rc)"
    sleep 10
    continue
  fi
  echo "[WRAPPER] FINAL exit ${FOLD} rc=$rc"
  exit "$rc"
done
