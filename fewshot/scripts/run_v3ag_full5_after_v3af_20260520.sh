#!/usr/bin/env bash
set -u

TAG="${1:-v3ag_full5_after_v3af_20260520}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3ag_full5"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

{
  echo "===== v3AG full5 launch $(date '+%F %T') tag=${TAG} ====="
  echo "scannetpp -> gpu6"
  echo "scannet200 -> gpu7"
} >> "${LOG_DIR}/v3ag_full5_${TAG}.log"

setsid -f "${PY}" scripts/run_cqg_v3_base_singleton_guard_full5_chain.py \
  --dataset scannetpp \
  --gpu 6 \
  --run-tag "${TAG}" \
  >> "${LOG_DIR}/scannetpp_gpu6_${TAG}.launcher.out" 2>&1 < /dev/null

setsid -f "${PY}" scripts/run_cqg_v3_base_singleton_guard_full5_chain.py \
  --dataset scannet200 \
  --gpu 7 \
  --run-tag "${TAG}" \
  >> "${LOG_DIR}/scannet200_gpu7_${TAG}.launcher.out" 2>&1 < /dev/null

{
  echo "launched_at=$(date '+%F %T')"
  echo "scannetpp_chain=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannetpp_gpu6"
  echo "scannet200_chain=${ROOT}/exp_chains/cqg_v3_base_singleton_guard_${TAG}_scannet200_gpu7"
} >> "${LOG_DIR}/v3ag_full5_${TAG}.log"
