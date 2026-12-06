#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
TAGS=(gw_migration_H100_k5_5epoch gw_migration_H150_k5_5epoch gw_migration_H250_k5_5epoch gw_migration_H400_k5_5epoch)
while true; do
  echo "===== wait $(date '+%F %T') ====="
  active=0
  echo GPU_ROWS
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
  for tag in "${TAGS[@]}"; do
    pid=$(cat "$BASE/logs/${tag}.pid" 2>/dev/null || echo missing)
    log=$BASE/logs/${tag}.out
    status=$BASE/logs/${tag}.status
    if [ "$pid" != missing ] && ps -p "$pid" >/dev/null 2>&1; then active=$((active+1)); state=running; else state=stopped; fi
    if grep -E "CUDA out of memory|torch.OutOfMemoryError|out of memory" "$log" >/dev/null 2>&1; then echo "OOM_DETECTED $tag"; tail -100 "$log"; exit 3; fi
    if grep -E "Traceback" "$log" >/dev/null 2>&1; then echo "TRACEBACK_DETECTED $tag"; tail -120 "$log"; exit 4; fi
    echo "--- $tag state=$state pid=$pid ---"
    cat "$status" 2>/dev/null || true
    grep -E "kmean :|Final mIoU|Saving best checkpoint|TRAIN_EXIT|GET_BASIS_EXIT" "$log" | tail -8 || true
  done
  echo "active=$active"
  if [ "$active" -eq 0 ]; then break; fi
  sleep 60
done
echo ALL_DONE
for tag in "${TAGS[@]}"; do
  echo "===== FINAL $tag ====="
  cat "$BASE/logs/${tag}.status" 2>/dev/null || true
  tail -80 "$BASE/logs/${tag}.out"
done
