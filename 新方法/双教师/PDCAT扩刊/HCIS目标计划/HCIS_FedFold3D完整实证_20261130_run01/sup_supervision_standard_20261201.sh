#!/usr/bin/env bash
# Replace only the local read-only supervision terminal. Never launch experiment work.
set -u
cd -- "$(dirname -- "$0")" || exit 1
GROUP=${1:-}
case "$GROUP" in
  gpu5|gpu6) ;;
  *) printf '%s\n' '监督分组必须是 gpu5 或 gpu6'; exit 1 ;;
esac
PROBE=/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP/supervision_standard_20261201.M8BQ0vaz/probe_supervision_standard_20261201.py
while true; do
  MSYS_NO_PATHCONV=1 python -I -B supervise_standard_20261201.py \
    --probe "$PROBE" \
    --group "$GROUP" \
    --evidence supervision_output_standard_20261201_run01 \
    --poll 60 --max-runtime 3600 --stall-seconds 5400
  rc=$?
  case "$rc" in
    42) continue ;;
    255) sleep 10; continue ;;
    0|1|2) exit "$rc" ;;
    *) printf '%s\n' '监督器自身异常，退出码1；远端实验未改动'; exit 1 ;;
  esac
done
