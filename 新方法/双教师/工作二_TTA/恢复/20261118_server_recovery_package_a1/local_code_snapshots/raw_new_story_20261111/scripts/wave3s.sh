#!/bin/bash
# Wave driver with explicit scope: wave3s.sh <stage> <scope>
set -u
N=/chencen005/users/duqifei/work2_decision_repair_20261111_v2
stage="$1"; scope="${2:-d12}"
for key in sc200_k5_r1 scpp_k5_r1; do
  for seed in 20261106 20261107; do
    echo "### $(date '+%F %T') $stage $key $seed $scope"
    bash "$N/scripts/run_stage2.sh" "$stage" "$key" "$seed" "$scope"
    echo "### rc=$? $stage $key $seed $scope"
  done
done
echo "### WAVE_DONE $stage $scope"
