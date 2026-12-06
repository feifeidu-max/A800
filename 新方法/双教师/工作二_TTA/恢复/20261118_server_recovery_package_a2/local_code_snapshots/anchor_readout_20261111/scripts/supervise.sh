#!/bin/bash
# Poll one remote stage until it reaches a terminal state. Read-only.
# Usage: supervise.sh <run_dir_name> [max_minutes]
set -u
R=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_anchor_readout_20261111_v1
run="$1"
max="${2:-90}"
deadline=$(( $(date +%s) + max * 60 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  state=$(ssh -o ConnectTimeout=20 a800 "if [ -f $R/runs/$run/seal.json ]; then echo SEALED; elif [ -f $R/runs/$run/terminal.json ]; then echo FAILED; else cat $R/runs/$run/progress.json 2>/dev/null | tr -d '\n'; fi")
  case "$state" in
    SEALED) echo "TERMINAL=sealed"; ssh -o ConnectTimeout=20 a800 "sha256sum $R/runs/$run/seal.json"; exit 0 ;;
    FAILED) echo "TERMINAL=failed"; ssh -o ConnectTimeout=20 a800 "cat $R/runs/$run/terminal.json | head -c 1200"; exit 1 ;;
    *) echo "progress: $state" ;;
  esac
  sleep 60
done
echo "TIMEOUT after ${max}m"
exit 2
