#!/usr/bin/env bash
set -u

ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/k10_smoke"
TAG="k10_rccs_guard_smoke_gpu5_20260522"
EXP_NAME="scannet200_k10_rccs_guard_smoke_regis1_gpu5_20260522"
OUT="${LOG_DIR}/${TAG}.out"
SUMMARY="${LOG_DIR}/${TAG}.log"

mkdir -p "${LOG_DIR}"

{
  echo "[$(date '+%F %T')] launch k10 smoke on physical GPU5"
  echo "repo=${REPO}"
  echo "exp=${EXP_NAME}"
} >> "${SUMMARY}"

(
  cd "${REPO}" || exit 1
  export CUDA_VISIBLE_DEVICES=5
  export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
  "${PY}" tools/train.py \
    --config-file configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k10_rcpl_cqg_v3_base_singleton_guard_smoke.py \
    --num-gpus 1 \
    --options \
      save_path="./exp/scannet200/${EXP_NAME}" \
      batch_size=1 \
      regis_train_list=[regis1] \
      test_pred_on_cpu=True \
      batch_size_val=1 \
      batch_size_test=1 \
      epoch=1 \
      eval_epoch=1
) >> "${OUT}" 2>&1

rc=$?
echo "[$(date '+%F %T')] finish k10 smoke rc=${rc}" >> "${SUMMARY}"
exit "${rc}"
