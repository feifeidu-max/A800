#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
PID=$(cat $BASE/logs/gw_smoke_get_basis_H180.pid)
LOG=$BASE/logs/gw_smoke_get_basis_H180.out
START=$(date +%s)
while ps -p "$PID" >/dev/null 2>&1; do
  if grep -E "CUDA out of memory|torch.OutOfMemoryError|out of memory" "$LOG" >/dev/null 2>&1; then echo OOM_DETECTED; exit 3; fi
  sleep 30
done
END=$(date +%s)
echo "pid=$PID elapsed=$((END-START))"
echo GPU_ROWS
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
echo LOG_TAIL
tail -120 "$LOG"
echo BASIS_FILES
find "$BASE/gw_smoke_H180_basis" -maxdepth 3 -type f | sort || true
