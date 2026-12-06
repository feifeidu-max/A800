#!/usr/bin/env bash
set -u

TAG="${1:-v3an_full5_v3j_vs_v3u_dual_dataset_20260521}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3an_full5_v3j_vs_v3u"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OFFICIAL_REPO="${ROOT}/gfs-vl-official"

mkdir -p "${LOG_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/v3an_${TAG}.log"
}

config_for() {
  local method="$1"
  case "${method}" in
    v3j)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard"
      ;;
    v3u)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain"
      ;;
    *)
      return 1
      ;;
  esac
}

slug_for() {
  local method="$1"
  case "${method}" in
    v3j)
      echo "cqg_v3_base_singleton_guard"
      ;;
    v3u)
      echo "cqg_v3u_static_partial_soft_retain"
      ;;
    *)
      return 1
      ;;
  esac
}

resolve_init() {
  local dataset="$1"
  local regis="$2"
  local candidates=()

  if [[ "${dataset}" == "scannet200" ]]; then
    case "${regis}" in
      regis1)
        candidates=(
          "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
        )
        ;;
      regis2)
        candidates=(
          "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis2_20260509_attempt01_bs12_chunk32768/model/regis2_model_last.pth"
        )
        ;;
      regis3)
        candidates=(
          "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis3_20260509_attempt01_bs12_chunk32768/model/regis3_model_last.pth"
        )
        ;;
      regis4)
        candidates=(
          "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis4_20260509_attempt01_bs12_chunk32768/model/regis4_model_last.pth"
        )
        ;;
      regis5)
        candidates=(
          "${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis5_20260509_attempt15_bs12_chunk32768/model/regis5_model_last.pth"
        )
        ;;
    esac
  else
    candidates=(
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_chain_orderfix_${regis}_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_${regis}_orderfix_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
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
  local method="$3"
  local regis="$4"

  local config
  local method_slug
  local init_from
  local backbone

  config="$(config_for "${method}")" || {
    log "unknown method=${method}"
    return 1
  }
  method_slug="$(slug_for "${method}")" || {
    log "unknown method=${method}"
    return 1
  }
  init_from="$(resolve_init "${dataset}" "${regis}")" || {
    log "missing init checkpoint dataset=${dataset} regis=${regis}"
    return 1
  }
  backbone="$(backbone_for "${dataset}")"
  if [[ ! -f "${backbone}" ]]; then
    log "missing backbone dataset=${dataset} path=${backbone}"
    return 1
  fi

  local exp_name="${dataset}_k5_rcpl_${method_slug}_${regis}_${TAG}"
  local out="${LOG_DIR}/${method_slug}_${dataset}_${regis}_gpu${gpu}_${TAG}.out"

  log "launch gpu=${gpu} dataset=${dataset} method=${method} regis=${regis} exp=${exp_name}"

  (
    cd "${RCPL_REPO}" || exit 1
    "${PY}" scripts/auto_resume_train.py \
      --dataset "${dataset}" \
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
      --option "backbone_weight=${backbone}"
  ) >> "${out}" 2>&1

  local rc=$?
  log "finish gpu=${gpu} dataset=${dataset} method=${method} regis=${regis} rc=${rc}"
  return "${rc}"
}

run_queue() {
  local gpu="$1"
  local dataset="$2"
  shift 2

  local task
  local method
  local regis
  for task in "$@"; do
    method="${task%%:*}"
    regis="${task##*:}"
    run_stage "${gpu}" "${dataset}" "${method}" "${regis}" || exit 1
  done
}

log "===== v3AN launch tag=${TAG}; GPU6=scannet200 10 tasks; GPU7=scannetpp 10 tasks; methods=v3J+v3U; serial queues ====="

setsid -f bash -c "$(declare -f log config_for slug_for resolve_init backbone_for run_stage run_queue); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; RCPL_REPO='${RCPL_REPO}'; OFFICIAL_REPO='${OFFICIAL_REPO}'; cd '${ROOT}' && run_queue 6 scannet200 v3j:regis1 v3j:regis2 v3j:regis3 v3j:regis4 v3j:regis5 v3u:regis1 v3u:regis2 v3u:regis3 v3u:regis4 v3u:regis5" \
  >> "${LOG_DIR}/v3an_scannet200_gpu6_${TAG}.launcher.out" 2>&1 < /dev/null

setsid -f bash -c "$(declare -f log config_for slug_for resolve_init backbone_for run_stage run_queue); TAG='${TAG}'; ROOT='${ROOT}'; PY='${PY}'; LOG_DIR='${LOG_DIR}'; RCPL_REPO='${RCPL_REPO}'; OFFICIAL_REPO='${OFFICIAL_REPO}'; cd '${ROOT}' && run_queue 7 scannetpp v3j:regis1 v3j:regis2 v3j:regis3 v3j:regis4 v3j:regis5 v3u:regis1 v3u:regis2 v3u:regis3 v3u:regis4 v3u:regis5" \
  >> "${LOG_DIR}/v3an_scannetpp_gpu7_${TAG}.launcher.out" 2>&1 < /dev/null

log "submitted gpu6=scannet200/v3j-full5+v3u-full5; gpu7=scannetpp/v3j-full5+v3u-full5"
