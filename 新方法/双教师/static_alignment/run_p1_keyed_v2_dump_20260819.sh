#!/usr/bin/env bash
# Dual-teacher P1 v2: self-validating keyed RegionPLC evidence dump on val (312 scenes).
# GPU 0 only. Ignores other users' jobs per project rule.
set -u
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
TAG="${TAG:-dualt_p1_keyed_v2_20260819}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
NUM_GPUS=1
SAVE_PATH="${REPO}/exp/scannet200/${TAG}"
LOG_DIR="${ROOT}/logs/${TAG}"
AUDIT_OUT="${LOG_DIR}/${TAG}.audit.out"
DONE_PATH="${LOG_DIR}/done_${TAG}.status"
START_PATH="${LOG_DIR}/start_${TAG}.status"
SUMMARY_PATH="${LOG_DIR}/summary_${TAG}.txt"
P1_DUMP_DIR="${P1_DUMP_DIR:-/chencen005/users/duqifei/regionplc_val_evidence/v2}"

mkdir -p "${LOG_DIR}"
if [[ -e "${SAVE_PATH}" || -e "${START_PATH}" || -e "${DONE_PATH}" ]]; then
  echo "Refusing to reuse existing tag/output: ${TAG}" >&2
  exit 2
fi
printf '{"tag":"%s","mode":"dualt_p1_keyed_v2","cuda_visible_devices":"%s","num_gpus":%s,"p1_dump_dir":"%s","started_at_epoch":%s}\n' \
  "${TAG}" "${CUDA_DEVICES}" "${NUM_GPUS}" "${P1_DUMP_DIR}" "$(date +%s)" > "${START_PATH}.$$"
mv -f "${START_PATH}.$$" "${START_PATH}"

cd "${REPO}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
export GFS_VL_GPU_ACTIVITY_DIR="${LOG_DIR}"
export TAG

CMD=(
  "${PY}" tools/train.py
  --config-file "configs/scannet200/novel_adapter_ucgra_v3_geopurify_p1_keyed_v2_20260819.py"
  --num-gpus "${NUM_GPUS}"
  --options
  save_path="exp/scannet200/${TAG}"
  audit_max_batches=-1
  p1_dump_dir="${P1_DUMP_DIR}"
  batch_size_val=1
  batch_size_test=1
  num_worker=2
)
printf '%q ' "${CMD[@]}" > "${LOG_DIR}/${TAG}.cmd"

set +e
"${CMD[@]}" > "${AUDIT_OUT}" 2>&1
RC=$?
set -e
DUMP_COUNT=$(ls "${P1_DUMP_DIR}"/*.npz 2>/dev/null | wc -l)
CHECK_COUNT=$(ls "${P1_DUMP_DIR}"/*.check.json 2>/dev/null | wc -l)
{
  echo "p1_rc=${RC}"
  echo "p1_dump_dir=${P1_DUMP_DIR}"
  echo "p1_dump_scenes=${DUMP_COUNT}"
  echo "p1_check_files=${CHECK_COUNT}"
  grep -E "P1-keyed-v2|Frozen audit|Traceback|Error|error|RuntimeError|CUDA out" "${AUDIT_OUT}" | tail -n 400
} > "${SUMMARY_PATH}"
printf '%s\n' "${RC}" > "${DONE_PATH}"
exit "${RC:-0}"