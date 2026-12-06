#!/usr/bin/env bash
set -u

ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
TAG="gfsvl_ps055_static_ai_regis3_scannet200_resume_gpu7_20260526_run1"
LOG_DIR="${ROOT}/logs/gfsvl_ps055_static_ai_regis3"
SAVE_PATH="exp/scannet200/scannet200_k5_ps055_static_ai_regis3_gfsvl_ps055_static_ai_regis3_gpu67_20260526_run1_direct_bs12"
CKPT="${SAVE_PATH}/model/regis3_model_last.pth"
OUT="${LOG_DIR}/scannet200_resume_gpu7_${TAG}.train.out"
EVAL_OUT="${LOG_DIR}/scannet200_resume_gpu7_${TAG}.eval.out"
DONE="${LOG_DIR}/done_${TAG}.status"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"

mkdir -p "${LOG_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

: > "${SUMMARY}"
rm -f "${DONE}"

echo "[$(date '+%F %T')] resume launch scannet200 regis3 on GPU7 from ${CKPT}" | tee -a "${OUT}"

CUDA_VISIBLE_DEVICES=7 "${PY}" tools/train.py \
  --config-file configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_ps055_static_ai.py \
  --num-gpus 1 \
  --options \
  save_path="${SAVE_PATH}" \
  weight="${CKPT}" \
  resume=True \
  backbone_weight="${ROOT}/exp/scannet200/ptv3_bk/model/model_best.pth" \
  regis_train_list=[regis3] \
  batch_size=12 \
  num_worker=8 \
  test_pred_on_cpu=True \
  batch_size_val=1 \
  batch_size_test=1 \
  epoch=20 \
  eval_epoch=20 \
  >> "${OUT}" 2>&1
train_rc=$?
echo "[$(date '+%F %T')] resume train finish rc=${train_rc}" | tee -a "${OUT}"

if [[ "${train_rc}" -ne 0 ]]; then
  echo "${train_rc}" > "${DONE}"
  exit "${train_rc}"
fi

CUDA_VISIBLE_DEVICES=7 "${PY}" tools/test.py \
  --config-file "${SAVE_PATH}/config.py" \
  --num-gpus 1 \
  --options \
  save_path="${SAVE_PATH}" \
  weight="${SAVE_PATH}/model/regis3_model_last.pth" \
  test_pred_on_cpu=True \
  batch_size_test=1 \
  > "${EVAL_OUT}" 2>&1
eval_rc=$?

"${PY}" - "${SAVE_PATH}/test.log" "${SUMMARY}" <<'PY'
import re
import sys

log, summary = sys.argv[1:3]
text = open(log, errors="ignore").read() if log else ""
pat = re.compile(
    r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc "
    r"([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"
)
matches = pat.findall(text)
result = "NO_RESULT"
if matches:
    m = matches[-1]
    result = (
        f"mIoU={m[0]} Base={m[1]} Novel={m[2]} "
        f"HM={m[3]} mAcc={m[4]} allAcc={m[5]}"
    )
with open(summary, "a", encoding="utf-8") as f:
    f.write(f"scannet200 gfsvl_ps055_static_ai_regis3 resume_gpu7 test {result} :: {log}\n")
PY

echo "${eval_rc}" > "${DONE}"
exit "${eval_rc}"
