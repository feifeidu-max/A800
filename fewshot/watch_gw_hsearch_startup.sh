#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
TAGS=(gw_migration_H100_k5_5epoch gw_migration_H150_k5_5epoch gw_migration_H250_k5_5epoch gw_migration_H400_k5_5epoch)
for i in $(seq 1 30); do
  echo "===== startup sample $i $(date '+%F %T') ====="
  alive=0; progress=0
  echo GPU_ROWS
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
  echo GPU_APPS
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits -i 4,5,6,7 2>/dev/null || true
  for tag in "${TAGS[@]}"; do
    pidfile=$BASE/logs/${tag}.pid
    log=$BASE/logs/${tag}.out
    pid=$(cat "$pidfile" 2>/dev/null || echo missing)
    echo "--- $tag pid=$pid ---"
    if [ "$pid" != missing ] && ps -p "$pid" -o pid,stat,etime,cmd --no-headers; then alive=$((alive+1)); fi
    tail -25 "$log" 2>/dev/null || true
    if grep -E "model done|cls :|kmean|Epoch: \[[0-9]+/[0-9]+\]|Train result|Final mIoU" "$log" >/dev/null 2>&1; then progress=$((progress+1)); fi
    if grep -E "CUDA out of memory|torch.OutOfMemoryError|out of memory|Traceback" "$log" >/dev/null 2>&1; then echo "ERROR_SEEN_IN_$tag"; fi
  done
  echo "alive=$alive progress=$progress"
  if [ "$progress" -ge 4 ]; then echo ALL_PROGRESS_CONFIRMED; exit 0; fi
  if [ "$alive" -eq 0 ]; then echo ALL_EXITED_EARLY; exit 0; fi
  sleep 30
done
echo STARTUP_TIMEOUT
exit 2
