#!/usr/bin/env bash
# Standard blocking supervision for one already-running aligned job; no scheduling.
set -u
cd -- "$(dirname -- "$0")" || exit 1
PROBE=${1:-}
EVIDENCE=${2:-aligned_generic}
case "$PROBE" in
  /chencen005/users/duqifei/hcis_fedfold_full_*/probe_*_standard_20261201.py) ;;
  *) printf '%s\n' '监督探针路径不符合预期'; exit 1 ;;
esac
while true; do
  MSYS_NO_PATHCONV=1 python -I -B supervise_aligned_only_standard_20261201.py \
    --probe "$PROBE" --group gpu6 --evidence "supervision_${EVIDENCE}" \
    --poll 60 --max-runtime 3600 --stall-seconds 7200
  rc=$?
  case "$rc" in
    42) continue ;;
    255) sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' '监督器自身异常，退出码1；远端实验未改动'; exit 1 ;;
  esac
done
