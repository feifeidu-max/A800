#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
TAG=gw_migration_H180_k5_5epoch_timed
PID=$(cat $BASE/logs/${TAG}.pid)
LOG=$BASE/logs/${TAG}.out
while ps -p $PID >/dev/null 2>&1
do
  if grep -E 'CUDA out of memory|torch.OutOfMemoryError|out of memory|Traceback' $LOG >/dev/null 2>&1; then echo ERROR; tail -120 $LOG; exit 3; fi
  sleep 30
done
echo DONE
cat $BASE/logs/${TAG}.status
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 || true
grep -E 'kmean :|GET_BASIS_EXIT|Final mIoU|Saving best checkpoint|TRAIN_EXIT|BASIS=' $LOG | tail -30
