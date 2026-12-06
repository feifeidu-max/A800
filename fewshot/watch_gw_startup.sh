#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
LOG=$BASE/logs/gw_smoke_pretrain_H180_1epoch_rerun1.out
PID=$(cat $BASE/logs/gw_smoke_pretrain_rerun1.pid)
for i in $(seq 1 30); do
  echo "===== sample $i $(date '+%F %T') ====="
  ps -p "$PID" -o pid,ppid,stat,etime,cmd --no-headers || true
  echo GPU_APPS
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits -i 4,5,6,7 2>/dev/null || true
  echo GPU_ROWS
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
  echo LOG_SIZE=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  tail -40 "$LOG" 2>/dev/null || true
  if ! ps -p "$PID" >/dev/null; then
    echo PROCESS_EXITED
    exit 0
  fi
  if grep -E "Epoch: \[[0-9]+/[0-9]+\]|Train result|Loss|Data" "$LOG" >/dev/null 2>&1; then
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i 4,5,6,7 2>/dev/null | grep -q "$PID"; then
      echo REAL_TRAINING_CONFIRMED
      exit 0
    fi
  fi
  sleep 30
done
echo STARTUP_TIMEOUT
exit 2
