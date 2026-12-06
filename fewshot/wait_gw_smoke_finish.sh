#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
PID=$(cat $BASE/logs/gw_smoke_pretrain_rerun1.pid)
LOG=$BASE/logs/gw_smoke_pretrain_H180_1epoch_rerun1.out
START=$(date +%s)
seen=0
while true; do
  if grep -E "=====\[Train\].*Loss|=====\[Valid\].*Loss" "$LOG" >/dev/null 2>&1; then seen=1; fi
  if ! ps -p "$PID" >/dev/null 2>&1; then break; fi
  if grep -E "CUDA out of memory|torch.OutOfMemoryError|out of memory" "$LOG" >/dev/null 2>&1; then echo OOM_DETECTED; exit 3; fi
  sleep 20
done
END=$(date +%s)
echo "pid=$PID elapsed=$((END-START)) seen_iter=$seen"
echo GPU_ROWS
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
echo LOG_TAIL
tail -120 "$LOG"
echo CHECKPOINTS
find "$BASE/gw_smoke_pretrain_rerun1" -type f | sort | sed -n '1,80p'
