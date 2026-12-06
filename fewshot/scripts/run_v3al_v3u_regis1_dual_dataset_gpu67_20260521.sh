#!/usr/bin/env bash
set -u

TAG="${1:-v3al_v3u_regis1_dual_dataset_clean_repeat_20260521}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3al_v3u_dual_dataset"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OFFICIAL_REPO="${ROOT}/gfs-vl-official"
CONFIG="semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain"
METHOD_SLUG="cqg_v3u_static_partial_soft_retain"
REGIS="regis1"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/v3al_${TAG}.log"
}

resolve_init() {
  local dataset="$1"
  local candidates=()
  if [[ "${dataset}" == "scannet200" ]]; then
    candidates=(
      "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    )
  else
    candidates=(
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_chain_orderfix_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    )
  fi

  local item
  for item in "${candidates[@]}"; do
    if [[ -f "${item}" ]]; then
      echo "${item}"
      return 0
    fi
  done
  return 1
}

backbone_for() {
  local dataset="$1"
  echo "${ROOT}/exp/${dataset}/ptv3_bk/model/model_best.pth"
}

run_stage() {
  local gpu="$1"
  local dataset="$2"
  local init_from
  local backbone
  init_from="$(resolve_init "${dataset}")" || {
    log "missing init checkpoint for dataset=${dataset}"
    return 1
  }
  backbone="$(backbone_for "${dataset}")"
  if [[ ! -f "${backbone}" ]]; then
    log "missing backbone dataset=${dataset} path=${backbone}"
    return 1
  fi

  local exp_name="${dataset}_k5_rcpl_${METHOD_SLUG}_${REGIS}_${TAG}"
  local out="${LOG_DIR}/${METHOD_SLUG}_${dataset}_${REGIS}_gpu${gpu}_${TAG}.out"
  log "launch gpu=${gpu} dataset=${dataset} regis=${REGIS} exp=${exp_name}"

  (
  cd "${RCPL_REPO}" || exit 1
  "${PY}" scripts/auto_resume_train.py \
    --dataset "${dataset}" \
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
    --regis "${REGIS}" \
    --poll-seconds 2 \
    --retry-oom-exhausted \
    --oom-exhausted-wait-seconds 1800 \
    --oom-exhausted-max-retries 0 \
    --rcpl-chunk-list 32768 \
    --no-auto-speedup-on-idle \
    --no-epoch-rebatch \
    --init-from "${init_from}" \
    --option "regis_train_list=[${REGIS}]" \
    --option "rcpl_similarity_chunk_size=32768" \
    --option "num_worker=8" \
    --option "test_pred_on_cpu=True" \
    --option "batch_size_val=1" \
    --option "batch_size_test=1" \
    --option "epoch=20" \
    --option "eval_epoch=20" \
    --option "backbone_weight=${backbone}"
  ) \
    >> "${out}" 2>&1

  local rc=$?
  log "finish gpu=${gpu} dataset=${dataset} regis=${REGIS} rc=${rc}"
  return "${rc}"
}

log "===== v3AL launch tag=${TAG}; GPU6=scannet200, GPU7=scannetpp; method=${METHOD_SLUG} ====="

setsid -f bash -c "$(declare -f log resolve_init backbone_for run_stage); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; RCPL_REPO='${RCPL_REPO}'; OFFICIAL_REPO='${OFFICIAL_REPO}'; CONFIG='${CONFIG}'; METHOD_SLUG='${METHOD_SLUG}'; REGIS='${REGIS}'; cd '${ROOT}' && run_stage 6 scannet200" \
  >> "${LOG_DIR}/v3u_scannet200_gpu6_${TAG}.launcher.out" 2>&1 < /dev/null

setsid -f bash -c "$(declare -f log resolve_init backbone_for run_stage); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; RCPL_REPO='${RCPL_REPO}'; OFFICIAL_REPO='${OFFICIAL_REPO}'; CONFIG='${CONFIG}'; METHOD_SLUG='${METHOD_SLUG}'; REGIS='${REGIS}'; cd '${ROOT}' && run_stage 7 scannetpp" \
  >> "${LOG_DIR}/v3u_scannetpp_gpu7_${TAG}.launcher.out" 2>&1 < /dev/null

log "submitted gpu6=scannet200/regis1/v3U, gpu7=scannetpp/regis1/v3U"
