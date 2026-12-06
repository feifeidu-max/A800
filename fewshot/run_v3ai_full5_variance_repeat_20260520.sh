#!/usr/bin/env bash
set -u

TAG="${1:-v3ai_full5_variance_repeat_20260520}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3ai_full5_variance"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

{
  echo "===== v3AI full5 variance repeat launch $(date '+%F %T') tag=${TAG} ====="
  echo "scannet200 regis1,regis2 -> gpu0"
  echo "scannet200 regis3,regis4,regis5 -> gpu7"
  echo "scannetpp regis1,regis2 -> gpu5"
  echo "scannetpp regis3,regis4,regis5 -> gpu6"
} >> "${LOG_DIR}/v3ai_full5_variance_${TAG}.log"

launch_queue() {
  local dataset="$1"
  local gpu="$2"
  local regis_list="$3"
  local label="$4"

  setsid -f "${PY}" scripts/run_cqg_v3_base_singleton_guard_full5_chain.py \
    --dataset "${dataset}" \
    --gpu "${gpu}" \
    --run-tag "${TAG}" \
    --regis-list "${regis_list}" \
    >> "${LOG_DIR}/${label}_${TAG}.launcher.out" 2>&1 < /dev/null
}

launch_queue scannet200 0 "regis1,regis2" "scannet200_regis1_2_gpu0"
launch_queue scannet200 7 "regis3,regis4,regis5" "scannet200_regis3_5_gpu7"
launch_queue scannetpp 5 "regis1,regis2" "scannetpp_regis1_2_gpu5"
launch_queue scannetpp 6 "regis3,regis4,regis5" "scannetpp_regis3_5_gpu6"

{
  echo "launched_at=$(date '+%F %T')"
  echo "chain_scannet200_gpu0=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannet200_gpu0"
  echo "chain_scannet200_gpu7=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannet200_gpu7"
  echo "chain_scannetpp_gpu5=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannetpp_gpu5"
  echo "chain_scannetpp_gpu6=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannetpp_gpu6"
} >> "${LOG_DIR}/v3ai_full5_variance_${TAG}.log"
