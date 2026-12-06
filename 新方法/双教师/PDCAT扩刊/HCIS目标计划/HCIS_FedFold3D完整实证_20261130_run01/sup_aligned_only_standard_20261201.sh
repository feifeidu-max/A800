#!/usr/bin/env bash
# Observe only the already-running aligned batch; next GPU jobs remain manual.
set -u
cd -- "$(dirname -- "$0")" || exit 1
PROBE=/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP/aligned_only_supervision_20261201.Uws6rYPD/probe_aligned_only_standard_20261201.py
while true; do
  MSYS_NO_PATHCONV=1 python -I -B supervise_aligned_only_standard_20261201.py \
    --probe "$PROBE" --group gpu6 \
    --evidence supervision_aligned_only_20261201_run01 \
    --poll 60 --max-runtime 3600 --stall-seconds 5400
  rc=$?
  case "$rc" in
    42) continue ;;
    255) sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' '对齐监督器自身异常，退出码1；远端实验未改动'; exit 1 ;;
  esac
done
