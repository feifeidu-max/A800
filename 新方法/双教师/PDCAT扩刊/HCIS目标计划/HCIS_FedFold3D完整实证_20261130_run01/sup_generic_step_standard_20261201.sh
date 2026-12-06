#!/usr/bin/env bash
# Supervise one manually admitted night step; the next step is always launched by hand.
set -u
cd -- "$(dirname -- "$0")" || exit 1
PROBE=${1:-}
EVIDENCE=${2:-night_step}
STALL=${3:-7200}
GROUP=${4:-gpu6}
case "$GROUP" in
  gpu5|gpu6) ;;
  *) printf '%s
' '监督分组必须是 gpu5 或 gpu6'; exit 1 ;;
esac
case "$PROBE" in
  /chencen005/users/duqifei/hcis_fedfold_full_*/probe_generic_step_standard_20261201.py) ;;
  *) printf '%s\n' '夜间步骤探针路径不符合预期'; exit 1 ;;
esac
mkdir -p "supervision_${EVIDENCE}"
last_key=""
last_change=$(date +%s)
while true; do
  OUT=$(MSYS_NO_PATHCONV=1 ssh -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 a800 \
    "/usr/bin/python3 -I -B $PROBE --group $GROUP" 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$OUT" ]; then
    printf '[%s] 监督连接中断，自动重连；远端实验继续运行\n' "$(date +%H:%M:%S)"
    sleep 30
    continue
  fi
  echo "$OUT" | grep -v -E '^(KEY|FINAL) '
  FINAL=$(echo "$OUT" | sed -n 's/^FINAL //p')
  KEY=$(echo "$OUT" | sed -n 's/^KEY //p')
  if [ -n "$FINAL" ]; then
    printf '[%s] 监督终态：退出码%s\n' "$(date +%H:%M:%S)" "$FINAL"
    exit "$FINAL"
  fi
  NOW=$(date +%s)
  if [ "$KEY" != "$last_key" ]; then
    last_key=$KEY
    last_change=$NOW
  elif [ $((NOW - last_change)) -ge "$STALL" ]; then
    printf '[%s] 连续无实质进展（退出码2）\n' "$(date +%H:%M:%S)"
    exit 2
  fi
  sleep 60
done
