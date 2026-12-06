#!/usr/bin/env bash
set -u

TAG="${1:-route11_v3u_component_regis1_20260527}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/${TAG}"
PID_DIR="${LOG_DIR}/pids_${TAG}"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OFFICIAL_REPO="${ROOT}/gfs-vl-official"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/${TAG}.launcher.log"
}

config_for() {
  local method="$1"
  case "${method}" in
    v3u_no_top2)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain"
      ;;
    v3y_static_empty)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3y_static_empty_rescue"
      ;;
    *)
      return 1
      ;;
  esac
}

method_options() {
  local method="$1"
  case "${method}" in
    v3u_no_top2)
      echo "--option rcpl_v3u_require_teacher_top2_agree=False"
      ;;
    v3y_static_empty)
      echo ""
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
      *)
        return 1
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

launch_task() {
  local gpu="$1"
  local dataset="$2"
  local method="$3"
  local regis="$4"

  local config
  local init_from
  local backbone
  local extra_opts
  local exp_name
  local out
  local pid_file

  config="$(config_for "${method}")" || {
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
  extra_opts="$(method_options "${method}")" || return 1

  exp_name="${dataset}_k5_${method}_${regis}_${TAG}"
  out="${LOG_DIR}/${method}_${dataset}_${regis}_gpu${gpu}_${TAG}.out"
  pid_file="${PID_DIR}/${method}_${dataset}_${regis}_gpu${gpu}.pid"

  log "launch gpu=${gpu} dataset=${dataset} method=${method} regis=${regis} exp=${exp_name}"
  (
    cd "${RCPL_REPO}" || exit 1
    # shellcheck disable=SC2086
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
      --option "backbone_weight=${backbone}" \
      ${extra_opts}
  ) >> "${out}" 2>&1 &
  echo "$!" > "${pid_file}"
  log "pid=$(cat "${pid_file}") pid_file=${pid_file} log=${out}"
}

summarize_results() {
  local summary="${LOG_DIR}/summary_${TAG}.txt"
  {
    echo "${TAG}"
    echo "regis1 component experiment: v3u_no_top2 on GPU6, v3y_static_empty on GPU7"
    echo "All jobs keep 5-shot and batch_size=12."
    echo
    find "${RCPL_REPO}/exp/scannet200" "${RCPL_REPO}/exp/scannetpp" \
      -maxdepth 1 -type d -name "*_${TAG}" | sort | while read -r exp_dir; do
        log_file="${exp_dir}/train.log"
        if [[ -f "${log_file}" ]]; then
          last_val="$(grep 'Val result: mIoU/Base/Novel/HM/mAcc/allAcc' "${log_file}" | tail -1 || true)"
          echo "$(basename "${exp_dir}") :: ${last_val:-NO_VAL_RESULT}"
        else
          echo "$(basename "${exp_dir}") :: NO_TRAIN_LOG"
        fi
      done
  } > "${summary}"
  log "summary=${summary}"
}

main() {
  : > "${LOG_DIR}/done_${TAG}.status"
  rm -f "${LOG_DIR}/done_${TAG}.status"

  launch_task 6 scannet200 v3u_no_top2 regis1 || exit 1
  launch_task 6 scannetpp v3u_no_top2 regis1 || exit 1
  launch_task 7 scannet200 v3y_static_empty regis1 || exit 1
  launch_task 7 scannetpp v3y_static_empty regis1 || exit 1

  local rc=0
  local pid_file
  for pid_file in "${PID_DIR}"/*.pid; do
    pid="$(cat "${pid_file}")"
    if ! wait "${pid}"; then
      rc=1
      log "task failed pid=${pid} pid_file=${pid_file}"
    else
      log "task finished pid=${pid} pid_file=${pid_file}"
    fi
  done
  summarize_results
  echo "${rc}" > "${LOG_DIR}/done_${TAG}.status"
  log "all done rc=${rc}"
  return "${rc}"
}

main "$@"
