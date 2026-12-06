#!/usr/bin/env bash
set -u

TAG="${1:-v3aj_scannetpp_lowtail_stability_20260521}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3aj_lowtail_stability"
BACKBONE="${ROOT}/exp/scannetpp/ptv3_bk/model/model_best.pth"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/v3aj_${TAG}.log"
}

resolve_scannetpp_init() {
  local regis="$1"
  local candidates=(
    "${ROOT}/gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_chain_orderfix_${regis}_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
    "${ROOT}/gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_${regis}_orderfix_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
  )
  local item
  for item in "${candidates[@]}"; do
    if [[ -f "${item}" ]]; then
      echo "${item}"
      return 0
    fi
  done
  return 1
}

run_stage() {
  local gpu="$1"
  local regis="$2"
  local config="$3"
  local method_slug="$4"
  local init_from
  init_from="$(resolve_scannetpp_init "${regis}")" || {
    log "missing init checkpoint for ${regis}"
    return 1
  }

  local exp_name="scannetpp_k5_rcpl_${method_slug}_${regis}_${TAG}"
  local out="${LOG_DIR}/${method_slug}_${regis}_gpu${gpu}_${TAG}.out"
  log "launch gpu=${gpu} method=${method_slug} regis=${regis} exp=${exp_name}"

  (
  cd "${RCPL_REPO}" || exit 1
  "${PY}" scripts/auto_resume_train.py \
    --dataset scannetpp \
    --config "${config}" \
    --exp-name "${exp_name}" \
    --gpu "${gpu}" \
    --auto-select-between-gpus "${gpu}" \
    --num-gpus 1 \
    --python "${PY}" \
    --bs-list 12 \
    --max-attempts 80 \
    --oom-fallback-bs 12 \
    --recovery-bs-list 12 \
    --regis "${regis}" \
    --poll-seconds 2 \
    --retry-oom-exhausted \
    --oom-exhausted-wait-seconds 1800 \
    --oom-exhausted-max-retries 0 \
    --rcpl-chunk-list 32768 \
    --no-auto-speedup-on-idle \
    --no-epoch-rebatch \
    --init-from "${init_from}" \
    --option "regis_train_list=[${regis}]" \
    --option "rcpl_similarity_chunk_size=32768" \
    --option "num_worker=8" \
    --option "test_pred_on_cpu=True" \
    --option "batch_size_val=1" \
    --option "batch_size_test=1" \
    --option "epoch=20" \
    --option "eval_epoch=20" \
    --option "backbone_weight=${BACKBONE}"
  ) \
    >> "${out}" 2>&1

  local rc=$?
  log "finish gpu=${gpu} method=${method_slug} regis=${regis} rc=${rc}"
  return "${rc}"
}

run_queue() {
  local gpu="$1"
  local config="$2"
  local method_slug="$3"
  shift 3
  local regis
  for regis in "$@"; do
    run_stage "${gpu}" "${regis}" "${config}" "${method_slug}" || exit 1
  done
}

if [[ ! -f "${BACKBONE}" ]]; then
  log "missing backbone ${BACKBONE}"
  exit 1
fi

log "===== v3AJ launch tag=${TAG}; only GPU6/GPU7 ====="

setsid -f bash -c "$(declare -f log resolve_scannetpp_init run_stage run_queue); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; BACKBONE='${BACKBONE}'; RCPL_REPO='${RCPL_REPO}'; cd '${ROOT}' && run_queue 6 semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard cqg_v3_base_singleton_guard regis1 regis4 regis5" \
  >> "${LOG_DIR}/v3j_repeat_gpu6_${TAG}.launcher.out" 2>&1 < /dev/null

setsid -f bash -c "$(declare -f log resolve_scannetpp_init run_stage run_queue); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; BACKBONE='${BACKBONE}'; RCPL_REPO='${RCPL_REPO}'; cd '${ROOT}' && run_queue 7 semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3x_static_partial_adaptive_retain cqg_v3x_static_partial_adaptive_retain regis1 regis4 regis5" \
  >> "${LOG_DIR}/v3x_adaptive_retain_gpu7_${TAG}.launcher.out" 2>&1 < /dev/null

log "submitted gpu6=v3J(regis1,regis4,regis5), gpu7=v3X(regis1,regis4,regis5)"
