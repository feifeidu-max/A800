#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
PID=$(cat $BASE/logs/gw_smoke_get_basis_H180.pid)
LOG=$BASE/logs/gw_smoke_get_basis_H180.out
for i in $(seq 1 30); do
  echo "===== sample $i $(date '+%F %T') ====="
  ps -p "$PID" -o pid,ppid,stat,etime,cmd --no-headers || true
  echo GPU_APPS
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits -i 4,5,6,7 2>/dev/null || true
  echo GPU_ROWS
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
  tail -50 "$LOG" 2>/dev/null || true
  if ! ps -p "$PID" >/dev/null; then echo PROCESS_EXITED; exit 0; fi
  if grep -E "model done|class name|kmeans|KMeans|GlobalKmeans|done" "$LOG" >/dev/null 2>&1; then echo BASIS_PROGRESS_CONFIRMED; exit 0; fi
  sleep 20
done
exit 2
