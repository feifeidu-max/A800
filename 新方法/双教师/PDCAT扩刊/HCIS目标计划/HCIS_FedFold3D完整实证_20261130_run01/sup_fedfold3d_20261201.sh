#!/usr/bin/env bash
# Blocking supervisor for the FedFold-3D two-GPU queues (re-entrant; FINAL only 0/1/2).
set -u
P=/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP
last_live=""
last_change=$(date +%s)
while true; do
  OUT=$(MSYS_NO_PATHCONV=1 ssh -o ConnectTimeout=25 -o ServerAliveInterval=15 a800 "/usr/bin/python3 -I -B $P/probe_supervise_20261201_d.py" 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$OUT" ]; then
    echo "[$(date +%H:%M:%S)] SSH 瞬断（rc=$rc），60 秒后重试；远端任务不受影响"
    sleep 60
    continue
  fi
  echo "$OUT" | grep -v -E '^(PROGRESS_KEY|ALL_DONE|FAILED) '
  KEY=$(echo "$OUT" | sed -n 's/^PROGRESS_KEY //p')
  ALL=$(echo "$OUT" | sed -n 's/^ALL_DONE //p')
  FAILS=$(echo "$OUT" | grep '^FAILED ' || true)
  if [ -n "$FAILS" ]; then
    echo "$FAILS" | sed 's/^FAILED /[异常] /'
    echo "[$(date +%H:%M:%S)] FINAL exit 1"
    exit 1
  fi
  if [ "$ALL" = "true" ]; then
    echo "[$(date +%H:%M:%S)] 全部轨道完赛 FINAL exit 0"
    exit 0
  fi
  NOW=$(date +%s)
  LIVE=$(echo "$KEY" | tr ':' '\n' | grep -v 'wait' | tr '\n' ' ')
  if [ -z "$LIVE" ]; then
    last_change=$NOW
    last_live=""
  elif [ "$LIVE" != "$last_live" ]; then
    last_live=$LIVE
    last_change=$NOW
  elif [ $((NOW - last_change)) -ge 5400 ]; then
    echo "[$(date +%H:%M:%S)] 连续 90 分钟无实质进展，FINAL exit 2"
    exit 2
  fi
  sleep 60
done
