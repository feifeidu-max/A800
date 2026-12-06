#!/usr/bin/env bash
# Blocking wait for the P0 subset: GPU5 retry chain (r3, r5, r1-101) terminal artifact.
set -u
P=/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP
DRIVER=3967909
for i in $(seq 1 420); do
  ST=$(MSYS_NO_PATHCONV=1 ssh -o ConnectTimeout=25 a800 "test -s $P/gpu5_retry_tail/completed.json && echo DONE || { test -d /proc/$DRIVER && echo ALIVE || echo DEAD; }" 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$ST" ]; then
    echo "[$(date +%H:%M:%S)] SSH 瞬断（rc=$rc），60 秒后重试"
    sleep 60
    continue
  fi
  if [ "$ST" = "DONE" ]; then
    echo "[$(date +%H:%M:%S)] P0 子集完成"
    MSYS_NO_PATHCONV=1 ssh a800 "cat $P/gpu5_retry_tail/completed.json"
    exit 0
  fi
  if [ "$ST" = "DEAD" ]; then
    echo "[$(date +%H:%M:%S)] GPU5 retry 驱动已退出但无 completed.json"
    exit 1
  fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] 等待超时"
exit 2
