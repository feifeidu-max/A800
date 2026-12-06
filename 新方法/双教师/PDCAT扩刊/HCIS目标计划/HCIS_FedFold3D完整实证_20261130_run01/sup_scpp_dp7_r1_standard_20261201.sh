#!/usr/bin/env bash
# Supervise one manually admitted seven-head supplement; never schedule the next scope.
set -u
cd -- "$(dirname -- "$0")" || exit 1
PROBE=/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP/scpp_dp7_r1_supervision_20261201.VIBPhOpl/probe_scpp_dp7_r1_standard_20261201.py
while true; do
  MSYS_NO_PATHCONV=1 python -I -B supervise_aligned_only_standard_20261201.py \
    --probe "$PROBE" --group gpu6 \
    --evidence supervision_scpp_dp7_r1_20261201_run01 \
    --poll 60 --max-runtime 3600 --stall-seconds 5400
  rc=$?
  case "$rc" in
    42) continue ;;
    255) sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' 'DP补充监督器自身异常，退出码1；远端实验未改动'; exit 1 ;;
  esac
done
