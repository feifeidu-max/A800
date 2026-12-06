#!/bin/bash
# Wave driver: predictions for one stage name over the declared keys and RNGs.
# Prints one line per job; never advances to evaluation by itself.
set -u
N=/chencen005/users/duqifei/work2_decision_repair_20261111_v2
stage="$1"
for key in sc200_k5_r1 scpp_k5_r1; do
  for seed in 20261106 20261107; do
    echo "### $(date '+%F %T') $stage $key $seed"
    bash "$N/scripts/run_stage1.sh" "$stage" "$key" "$seed" d12
    echo "### rc=$? $stage $key $seed"
  done
done
echo "### WAVE_DONE $stage"
