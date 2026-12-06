#!/usr/bin/env bash
set -u

TAG="${1:-route14_k1_smoke_gpu67_20260528_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/route14_k1_smoke"
BS="${BS:-12}"
NUM_WORKER="${NUM_WORKER:-15}"
CHUNK="${CHUNK:-32768}"

mkdir -p "${LOG_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/supervisor_${TAG}.out"
}

run_one() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k1.py"
  local backbone="${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
  local save_path="exp/${dataset}/${dataset}_k1_baseline_smoke_${split}_${TAG}_bs${BS}"
  local out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.train.out"

  log "smoke launch dataset=${dataset} split=${split} gpu=${gpu} bs=${BS} workers=${NUM_WORKER}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    backbone_weight="${backbone}" \
    regis_train_list="[${split}]" \
    batch_size="${BS}" \
    num_worker="${NUM_WORKER}" \
    test_pred_on_cpu=True \
    batch_size_val=1 \
    batch_size_test=1 \
    epoch=20 \
    eval_epoch=20 \
    rcpl_similarity_chunk_size="${CHUNK}" \
    > "${out}" 2>&1
}

has_error() {
  local out="$1"
  grep -E -q "Traceback|RuntimeError|CUDA out of memory|Unexpected bus error|killed by signal" "${out}" 2>/dev/null
}

has_progress() {
  local out="$1"
  grep -E -q "Start Training|Train: \\[[0-9]+/[0-9]+\\]\\[[0-9]+/[0-9]+\\]" "${out}" 2>/dev/null
}

stop_pid() {
  local pid="$1"
  kill "${pid}" 2>/dev/null || true
  sleep 2
  kill -9 "${pid}" 2>/dev/null || true
}

: > "${LOG_DIR}/supervisor_${TAG}.out"

out200="${LOG_DIR}/scannet200_regis1_gpu6_${TAG}.train.out"
outpp="${LOG_DIR}/scannetpp_regis1_gpu7_${TAG}.train.out"
rm -f "${out200}" "${outpp}"

run_one scannet200 regis1 6 &
pid200=$!
run_one scannetpp regis1 7 &
pidpp=$!

deadline=$((SECONDS + 360))
ok200=0
okpp=0
rc=1

while [[ "${SECONDS}" -lt "${deadline}" ]]; do
  if has_error "${out200}"; then
    log "smoke fail scannet200; see ${out200}"
    rc=2
    break
  fi
  if has_error "${outpp}"; then
    log "smoke fail scannetpp; see ${outpp}"
    rc=3
    break
  fi
  if [[ "${ok200}" -eq 0 ]] && has_progress "${out200}"; then
    ok200=1
    log "smoke progress confirmed scannet200"
  fi
  if [[ "${okpp}" -eq 0 ]] && has_progress "${outpp}"; then
    okpp=1
    log "smoke progress confirmed scannetpp"
  fi
  if [[ "${ok200}" -eq 1 && "${okpp}" -eq 1 ]]; then
    rc=0
    break
  fi
  sleep 5
done

if [[ "${rc}" -ne 0 && "${SECONDS}" -ge "${deadline}" ]]; then
  log "smoke timeout; scannet200_ok=${ok200} scannetpp_ok=${okpp}"
fi

stop_pid "${pid200}"
stop_pid "${pidpp}"
log "smoke finish rc=${rc} scannet200_ok=${ok200} scannetpp_ok=${okpp}"
exit "${rc}"
