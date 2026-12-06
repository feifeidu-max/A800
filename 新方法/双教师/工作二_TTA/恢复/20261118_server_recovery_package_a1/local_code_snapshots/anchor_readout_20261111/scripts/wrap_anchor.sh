#!/usr/bin/env bash
# Re-entrant wrapper for one background supervision terminal.
# FINAL exit only on 0 (sealed) / 1 (failed) / 2 (stalled). 42 and 255 re-enter.
set -u
D="C:/Ai/a800/新方法/双教师/工作二_TTA/anchor_readout_20261111/scripts"
RUN="${1:?need run name}"
JOB="${2:-$RUN}"
ITER=0
while true; do
  ITER=$((ITER+1))
  echo "[WRAPPER] ===== round $ITER start $(date) ====="
  bash "$D/supervise_anchor.sh" --run "$RUN" --job "$JOB" --gpu 7 --poll 60 --budget 3600 --stall-min 45
  rc=$?
  echo "[WRAPPER] round $ITER rc=$rc $(date)"
  if [ "$rc" -eq 42 ] || [ "$rc" -eq 255 ]; then
    echo "[WRAPPER] re-entering (rc=$rc)"
    sleep 10
    continue
  fi
  echo "[WRAPPER] FINAL exit rc=$rc"
  exit "$rc"
done
