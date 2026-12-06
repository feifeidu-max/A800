#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
LOG=$BASE/logs/gw_smoke_pretrain_H180_1epoch.out
PIDFILE=$BASE/logs/gw_smoke_pretrain.pid
echo "PIDFILE_EXISTS=$(test -f "$PIDFILE" && echo yes || echo no)"
if [ -f "$PIDFILE" ]; then
  PID=$(cat "$PIDFILE")
  echo "PID=$PID"
  ps -p "$PID" -o pid,ppid,stat,etime,cmd --no-headers || true
else
  PID=2133134
  echo "PIDFILE missing, fallback PID=$PID"
  ps -p "$PID" -o pid,ppid,stat,etime,cmd --no-headers || true
fi
echo GPU_APPS
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits -i 4,5,6,7 2>/dev/null || true
echo GPU_ROWS
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
echo LOG_EXISTS=$(test -f "$LOG" && echo yes || echo no)
if [ -f "$LOG" ]; then
  echo LOG_SIZE=$(stat -c %s "$LOG")
  echo ---LOGTAIL---
  tail -120 "$LOG"
fi
echo OUT_DIRS
find "$BASE" -maxdepth 3 -type f | sort | sed -n '1,120p'
