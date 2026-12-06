#!/usr/bin/env bash
# Watch one already-authorized booking; reaching its window only wakes the agent.
set -u
cd -- "$(dirname -- "$0")" || exit 1
RID=${1:-}
case "$RID" in
  74|75) ;;
  *) printf '%s\n' '只监督已核验的预约74或75'; exit 1 ;;
esac
while true; do
  MSYS_NO_PATHCONV=1 python -I -B watch_reserved_window_20261201.py \
    --reservation-id "$RID" --evidence "supervision_booking_${RID}_20261201_run01"
  rc=$?
  case "$rc" in
    42) continue ;;
    255) printf '%s\n' '预约监督连接中断，自动重连；实验不受影响'; sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' '预约监督自身异常，退出码1'; exit 1 ;;
  esac
done
