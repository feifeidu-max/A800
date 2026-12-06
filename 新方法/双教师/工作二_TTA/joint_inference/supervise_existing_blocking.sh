#!/usr/bin/env bash
set -u
D='C:/Ai/a800/新方法/双教师/工作二_TTA/joint_inference'
ITER=0
while true; do
  ITER=$((ITER+1))
  printf '[WRAPPER] supervision round %s\n' "$ITER"
  PYTHONUTF8=1 python -u "$D/supervise_existing_round.py" "$@"
  rc=$?
  printf '[WRAPPER] round=%s rc=%s\n' "$ITER" "$rc"
  if [ "$rc" -eq 42 ] || [ "$rc" -eq 255 ]; then
    sleep 10
    continue
  fi
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then
    rc=1
  fi
  printf '[WRAPPER] FINAL exit rc=%s\n' "$rc"
  exit "$rc"
done
