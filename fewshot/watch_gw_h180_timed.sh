#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
TAG=gw_migration_H180_k5_5epoch_timed
PID=$(cat $BASE/logs/${TAG}.pid)
LOG=$BASE/logs/${TAG}.out
for i in $(seq 1 20)
do
  echo "===== sample $i $(date '+%F %T') ====="
  ps -p $PID -o pid,ppid,stat,etime,cmd --no-headers || true
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
  tail -40 $LOG 2>/dev/null || true
  if ! ps -p $PID >/dev/null 2>&1; then echo EXITED; exit 0; fi
  if grep -E 'model done|cls :|kmean :|Epoch: \[[0-9]+/[0-9]+\]|Final mIoU' $LOG >/dev/null 2>&1; then echo PROGRESS_CONFIRMED; exit 0; fi
  sleep 20
done
exit 2
