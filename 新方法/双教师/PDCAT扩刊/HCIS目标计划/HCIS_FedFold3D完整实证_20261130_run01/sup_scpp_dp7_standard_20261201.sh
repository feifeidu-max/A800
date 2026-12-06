#!/usr/bin/env bash
# Supervise one manually admitted DP supplement, including its completed predecessors.
set -u
cd -- "$(dirname -- "$0")" || exit 1
PROBE=${1:-}
REG=${2:-}
case "$REG" in
  1|2|3|4|5) ;;
  *) printf '%s\n' '注册号必须是1至5'; exit 1 ;;
esac
case "$PROBE" in
  /chencen005/users/duqifei/hcis_fedfold_full_*/probe_scpp_dp7_standard_20261201.py) ;;
  *) printf '%s\n' '监督探针路径不符合预期'; exit 1 ;;
esac
while true; do
  MSYS_NO_PATHCONV=1 python -I -B supervise_aligned_only_standard_20261201.py \
    --probe "$PROBE" --group gpu6 \
    --evidence "supervision_scpp_dp7_r${REG}_20261201_run01" \
    --poll 60 --max-runtime 3600 --stall-seconds 5400
  rc=$?
  case "$rc" in
    42) continue ;;
    255) sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' 'DP补充监督器自身异常，退出码1；远端实验未改动'; exit 1 ;;
  esac
done
