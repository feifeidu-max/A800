#!/usr/bin/env bash
set -u
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
for tag in gw_migration_H100_k5_5epoch gw_migration_H150_k5_5epoch gw_migration_H250_k5_5epoch gw_migration_H400_k5_5epoch
do
  echo ===== $tag =====
  pidfile=$BASE/logs/${tag}.pid
  status=$BASE/logs/${tag}.status
  log=$BASE/logs/${tag}.out
  if [ -f $pidfile ]; then pid=$(cat $pidfile); else pid=missing; fi
  echo PID=$pid
  if [ x$pid != xmissing ]; then ps -p $pid -o pid,ppid,stat,etime,cmd --no-headers || echo pid_not_running; fi
  echo STATUS
  if [ -f $status ]; then cat $status; else echo no_status; fi
  echo LOG_SIZE
  if [ -f $log ]; then stat -c %s $log; else echo missing; fi
  echo LAST_MARKERS
  if [ -f $log ]; then grep -E 'GET_BASIS_EXIT|TRAIN_EXIT|Traceback|RuntimeError|Error|kmean :|Final mIoU|Saving best checkpoint|BASIS=' $log | tail -30 || true; fi
  echo TAIL
  if [ -f $log ]; then tail -40 $log; fi
done
