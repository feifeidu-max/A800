#!/usr/bin/env bash

set -uo pipefail

DATASET="${1:-}"
GPU="${2:-}"
TAG="${3:-priority8_20260519}"

REPO="/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-10800}"
OOM_WAIT_SECONDS="${OOM_WAIT_SECONDS:-30}"

if [[ -z "${DATASET}" || -z "${GPU}" ]]; then
  echo "Usage: $0 <scannetpp|scannet200> <gpu_id> [tag]"
  exit 2
fi

case "${DATASET}" in
  scannetpp)
    INIT_FROM="/duqifei/duqifei/fewshot/gfs-vl-official/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_regis1_orderfix_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    BACKBONE="/duqifei/duqifei/fewshot/exp/scannetpp/ptv3_bk/model/model_best.pth"
    ;;
  scannet200)
    INIT_FROM="/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth"
    BACKBONE="/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"
    ;;
  *)
    echo "Unknown dataset: ${DATASET}"
    exit 2
    ;;
esac

cd "${REPO}" || exit 1
mkdir -p logs/priority8

QUEUE_LOG="logs/priority8/${DATASET}_gpu${GPU}_${TAG}.log"
echo "===== priority-eight queue start $(date '+%F %T') dataset=${DATASET} gpu=${GPU} tag=${TAG} =====" | tee -a "${QUEUE_LOG}"
echo "MAX_RUNTIME_SECONDS=${MAX_RUNTIME_SECONDS} OOM_WAIT_SECONDS=${OOM_WAIT_SECONDS}" | tee -a "${QUEUE_LOG}"

# Priority order from action route 5, mapped to currently runnable configs.
METHODS=(
  "01|v3aa_candidate_persistence_logging|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3aa_candidate_persistence_logging|E01 persistence-ledger/logging first"
  "02|v3x_static_partial_adaptive_retain|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3x_static_partial_adaptive_retain|E03 adaptive static-partial retain"
  "03|v3ad_top2_soft_label|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3ad_top2_soft_label|E06 top2 label relaxation"
  "04|v3ab_prototype_fusion_candidate|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3ab_prototype_fusion_candidate|E04 prototype likelihood/fusion proxy"
  "05|v3v_candidate_ema_cache|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3v_candidate_ema_cache|E02 temporal/prototype EMA proxy"
  "06|v3w_dynamic_static_soft_consistency|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3w_dynamic_static_soft_consistency|E07 teacher consistency lightweight proxy"
  "07|v3z_bucket_partial_weight|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3z_bucket_partial_weight|E05 bucket/query-aware partial-weight proxy"
  "08|v3ac_region_weak_prior_only|semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3ac_region_weak_prior_only|E08 region weak prior last"
)

status_of() {
  local state_path="$1"
  if [[ ! -f "${state_path}" ]]; then
    echo "missing"
    return 0
  fi
  "${PY}" - "${state_path}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    print(json.loads(path.read_text(encoding="utf-8")).get("status", "unknown"))
except Exception:
    print("unreadable")
PY
}

stop_exp_processes() {
  local exp_name="$1"
  pkill -TERM -f "${exp_name}" 2>/dev/null || true
  sleep 30
  pkill -KILL -f "${exp_name}" 2>/dev/null || true
}

run_one() {
  local idx="$1"
  local method="$2"
  local config="$3"
  local label="$4"
  local exp_name="${DATASET}_k5_rcpl_cqg_${method}_regis1_bs12_chunk32768_${TAG}_p${idx}"
  local state_path="${REPO}/exp/${DATASET}/${exp_name}/supervisor_state.json"
  local existing_status
  existing_status="$(status_of "${state_path}")"

  echo "----- $(date '+%F %T') p${idx} ${method}: ${label}; existing_status=${existing_status} -----" | tee -a "${QUEUE_LOG}"
  if [[ "${existing_status}" == "success" ]]; then
    echo "skip ${exp_name}: already success" | tee -a "${QUEUE_LOG}"
    return 0
  fi

  "${PY}" scripts/auto_resume_train.py \
    --dataset "${DATASET}" \
    --config "${config}" \
    --exp-name "${exp_name}" \
    --gpu "${GPU}" \
    --auto-select-between-gpus "${GPU}" \
    --num-gpus 1 \
    --python "${PY}" \
    --bs-list 12 \
    --max-attempts 80 \
    --oom-fallback-bs 12 \
    --recovery-bs-list 12 \
    --regis regis1 \
    --poll-seconds 2 \
    --retry-oom-exhausted \
    --oom-exhausted-wait-seconds "${OOM_WAIT_SECONDS}" \
    --oom-exhausted-max-retries 0 \
    --rcpl-chunk-list 32768 \
    --no-auto-speedup-on-idle \
    --no-epoch-rebatch \
    --init-from "${INIT_FROM}" \
    --option "regis_train_list=[regis1]" \
    --option "rcpl_similarity_chunk_size=32768" \
    --option "num_worker=8" \
    --option "test_pred_on_cpu=True" \
    --option "batch_size_val=1" \
    --option "batch_size_test=1" \
    --option "epoch=20" \
    --option "eval_epoch=20" \
    --option "backbone_weight=${BACKBONE}" &

  local sup_pid=$!
  local start_ts
  start_ts="$(date +%s)"
  local rc=0

  while kill -0 "${sup_pid}" 2>/dev/null; do
    sleep 60
    local now_ts elapsed
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if (( elapsed > MAX_RUNTIME_SECONDS )); then
      echo "TIME_LIMIT p${idx} ${method}: elapsed=${elapsed}s > ${MAX_RUNTIME_SECONDS}s; terminate exp=${exp_name}" | tee -a "${QUEUE_LOG}"
      stop_exp_processes "${exp_name}"
      wait "${sup_pid}" 2>/dev/null || true
      rc=124
      break
    fi
  done

  if (( rc == 0 )); then
    wait "${sup_pid}"
    rc=$?
  fi

  local final_status
  final_status="$(status_of "${state_path}")"
  echo "----- $(date '+%F %T') p${idx} ${method} done rc=${rc} final_status=${final_status} -----" | tee -a "${QUEUE_LOG}"
  return 0
}

for item in "${METHODS[@]}"; do
  IFS='|' read -r idx method config label <<< "${item}"
  run_one "${idx}" "${method}" "${config}" "${label}"
done

echo "===== priority-eight queue end $(date '+%F %T') dataset=${DATASET} gpu=${GPU} tag=${TAG} =====" | tee -a "${QUEUE_LOG}"
