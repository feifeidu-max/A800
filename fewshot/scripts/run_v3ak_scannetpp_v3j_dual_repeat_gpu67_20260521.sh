#!/usr/bin/env bash
set -u

TAG_BASE="${1:-v3ak_scannetpp_v3j_dual_repeat_20260521}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3ak_v3j_dual_repeat"
BACKBONE="${ROOT}/exp/scannetpp/ptv3_bk/model/model_best.pth"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
CONFIG="semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard"
METHOD_SLUG="cqg_v3_base_singleton_guard"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/v3ak_${TAG_BASE}.log"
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
  local tag="$3"
  local init_from
  init_from="$(resolve_scannetpp_init "${regis}")" || {
    log "missing init checkpoint for ${regis}"
    return 1
  }

  local exp_name="scannetpp_k5_rcpl_${METHOD_SLUG}_${regis}_${tag}"
  local out="${LOG_DIR}/${METHOD_SLUG}_${regis}_gpu${gpu}_${tag}.out"
  log "launch gpu=${gpu} regis=${regis} tag=${tag} exp=${exp_name}"

  (
  cd "${RCPL_REPO}" || exit 1
  "${PY}" scripts/auto_resume_train.py \
    --dataset scannetpp \
    --config "${CONFIG}" \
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
  log "finish gpu=${gpu} regis=${regis} tag=${tag} rc=${rc}"
  return "${rc}"
}

run_queue() {
  local gpu="$1"
  local tag="$2"
  shift 2
  local regis
  for regis in "$@"; do
    run_stage "${gpu}" "${regis}" "${tag}" || exit 1
  done
}

if [[ ! -f "${BACKBONE}" ]]; then
  log "missing backbone ${BACKBONE}"
  exit 1
fi

log "===== v3AK launch tag_base=${TAG_BASE}; only GPU6/GPU7; method=${METHOD_SLUG} ====="

TAG_R2="${TAG_BASE}_r2"
TAG_R3="${TAG_BASE}_r3"

setsid -f bash -c "$(declare -f log resolve_scannetpp_init run_stage run_queue); TAG_BASE='${TAG_BASE}'; TAG_R2='${TAG_R2}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; BACKBONE='${BACKBONE}'; RCPL_REPO='${RCPL_REPO}'; CONFIG='${CONFIG}'; METHOD_SLUG='${METHOD_SLUG}'; cd '${ROOT}' && run_queue 6 '${TAG_R2}' regis1 regis4 regis5" \
  >> "${LOG_DIR}/v3j_repeat_gpu6_${TAG_R2}.launcher.out" 2>&1 < /dev/null

setsid -f bash -c "$(declare -f log resolve_scannetpp_init run_stage run_queue); TAG_BASE='${TAG_BASE}'; TAG_R3='${TAG_R3}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; BACKBONE='${BACKBONE}'; RCPL_REPO='${RCPL_REPO}'; CONFIG='${CONFIG}'; METHOD_SLUG='${METHOD_SLUG}'; cd '${ROOT}' && run_queue 7 '${TAG_R3}' regis1 regis4 regis5" \
  >> "${LOG_DIR}/v3j_repeat_gpu7_${TAG_R3}.launcher.out" 2>&1 < /dev/null

log "submitted gpu6=v3J(regis1,regis4,regis5, tag=${TAG_R2}), gpu7=v3J(regis1,regis4,regis5, tag=${TAG_R3})"
