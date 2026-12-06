#!/usr/bin/env bash
set -u

TAG="${1:-v3ar_eccs_staged_until_full5_20260522}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3ar_eccs_stages"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OFFICIAL_REPO="${ROOT}/gfs-vl-official"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
export PYTHONPATH="${RCPL_REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${ROOT}" || exit 1

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/supervise_${TAG}.log"
}

config_for() {
  local method="$1"
  case "${method}" in
    v3v)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3v_candidate_ema_cache"
      ;;
    region)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3o_region_prior_ultralight"
      ;;
    eccs_lite)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_eccs_lite"
      ;;
    guard)
      echo "semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3_base_singleton_guard"
      ;;
    *)
      return 1
      ;;
  esac
}

slug_for() {
  local method="$1"
  case "${method}" in
    v3v)
      echo "candidate_fusion_v3v"
      ;;
    region)
      echo "region_prior_ultralight"
      ;;
    eccs_lite)
      echo "eccs_lite_impl0"
      ;;
    guard)
      echo "rccs_guard_v3j"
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
        candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth")
        ;;
      regis2)
        candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis2_20260509_attempt01_bs12_chunk32768/model/regis2_model_last.pth")
        ;;
      regis3)
        candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis3_20260509_attempt01_bs12_chunk32768/model/regis3_model_last.pth")
        ;;
      regis4)
        candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis4_20260509_attempt01_bs12_chunk32768/model/regis4_model_last.pth")
        ;;
      regis5)
        candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis5_20260509_attempt15_bs12_chunk32768/model/regis5_model_last.pth")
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

run_train_wait() {
  local stage="$1"
  local gpu="$2"
  local dataset="$3"
  local method="$4"
  local regis="$5"
  local config method_slug init_from backbone exp_name out

  config="$(config_for "${method}")" || return 1
  method_slug="$(slug_for "${method}")" || return 1
  init_from="$(resolve_init "${dataset}" "${regis}")" || {
    log "missing init checkpoint stage=${stage} dataset=${dataset} regis=${regis}"
    return 1
  }
  backbone="$(backbone_for "${dataset}")"
  if [[ ! -f "${backbone}" ]]; then
    log "missing backbone stage=${stage} dataset=${dataset} path=${backbone}"
    return 1
  fi

  exp_name="${dataset}_k5_rcpl_${method_slug}_${regis}_${TAG}_${stage}"
  attempt_dir="${RCPL_REPO}/exp/${dataset}/${exp_name}_direct_bs12"
  out="${LOG_DIR}/${stage}_${method_slug}_${dataset}_${regis}_gpu${gpu}.train.out"

  log "train launch stage=${stage} gpu=${gpu} dataset=${dataset} method=${method} regis=${regis} exp=${exp_name}"
  (
    cd "${RCPL_REPO}" || exit 1
    PYTHONPATH="${RCPL_REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
      --config-file "configs/${dataset}/${config}.py" \
      --num-gpus 1 \
      --options \
      "save_path=${attempt_dir}" \
      "batch_size=12" \
      "weight=${init_from}" \
      "regis_train_list=[${regis}]" \
      "rcpl_similarity_chunk_size=32768" \
      "num_worker=8" \
      "test_pred_on_cpu=True" \
      "batch_size_val=1" \
      "batch_size_test=1" \
      "epoch=20" \
      "eval_epoch=20" \
      "backbone_weight=${backbone}"
  ) > "${out}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${PID_DIR}/${stage}_${dataset}_${method}_${regis}_train.pid"
  wait "${pid}"
  local rc=$?
  log "train finish stage=${stage} dataset=${dataset} method=${method} regis=${regis} rc=${rc} pid=${pid}"
  return "${rc}"
}

latest_attempt_dir() {
  local dataset="$1"
  local exp_name="$2"
  local direct="${RCPL_REPO}/exp/${dataset}/${exp_name}_direct_bs12"
  if [[ -d "${direct}" ]]; then
    echo "${direct}"
    return 0
  fi
  find "${RCPL_REPO}/exp/${dataset}" -maxdepth 1 -type d -name "${exp_name}_attempt*" | sort | tail -1
}

run_eval_wait() {
  local stage="$1"
  local gpu="$2"
  local dataset="$3"
  local method="$4"
  local regis="$5"
  local method_slug exp_name attempt_dir cfg ckpt out

  method_slug="$(slug_for "${method}")" || return 1
  exp_name="${dataset}_k5_rcpl_${method_slug}_${regis}_${TAG}_${stage}"
  attempt_dir="$(latest_attempt_dir "${dataset}" "${exp_name}")"
  if [[ -z "${attempt_dir}" || ! -d "${attempt_dir}" ]]; then
    log "eval skip missing attempt stage=${stage} dataset=${dataset} method=${method} regis=${regis}"
    return 1
  fi
  cfg="${attempt_dir}/config.py"
  ckpt="${attempt_dir}/model/${regis}_model_last.pth"
  out="${LOG_DIR}/${stage}_${method_slug}_${dataset}_${regis}_gpu${gpu}.eval.out"
  if [[ ! -f "${cfg}" || ! -f "${ckpt}" ]]; then
    log "eval skip missing cfg/ckpt stage=${stage} cfg=${cfg} ckpt=${ckpt}"
    return 1
  fi

  log "eval launch stage=${stage} gpu=${gpu} dataset=${dataset} method=${method} regis=${regis}"
  (
    cd "${RCPL_REPO}" || exit 1
    PYTHONPATH="${RCPL_REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
      --config-file "${cfg}" \
      --num-gpus 1 \
      --options \
      save_path="${attempt_dir}" \
      weight="${ckpt}" \
      batch_size_test=1 \
      test_pred_on_cpu=True
  ) > "${out}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${PID_DIR}/${stage}_${dataset}_${method}_${regis}_eval.pid"
  wait "${pid}"
  local rc=$?
  log "eval finish stage=${stage} dataset=${dataset} method=${method} regis=${regis} rc=${rc} pid=${pid}"
  return "${rc}"
}

parse_stage_results() {
  local stage="$1"
  "${PY}" - "${RCPL_REPO}" "${TAG}" "${stage}" "${SUMMARY}" <<'PY'
from pathlib import Path
import re
import sys

repo = Path(sys.argv[1])
tag = sys.argv[2]
stage = sys.argv[3]
summary = Path(sys.argv[4])
val_re = re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)")
rows = []
for pattern in (f"exp/*/*{tag}_{stage}*/train.log", f"exp/*/*{tag}_{stage}*/test.log"):
  for f in repo.glob(pattern):
    text = f.read_text(errors="ignore")
    matches = val_re.findall(text)
    if not matches:
        continue
    vals = tuple(float(x) for x in matches[-1])
    rows.append((str(f), vals))
with summary.open("a", encoding="utf-8") as w:
    w.write(f"\n[{stage}] results\n")
    for path, vals in sorted(rows):
        w.write(
            f"mIoU={vals[0]:.4f} Base={vals[1]:.4f} Novel={vals[2]:.4f} "
            f"HM={vals[3]:.4f} mAcc={vals[4]:.4f} allAcc={vals[5]:.4f} :: {path}\n"
        )
print(f"parsed {len(rows)} result lines for {stage}")
if not rows:
    sys.exit(2)
PY
}

run_queue_wait() {
  local stage="$1"
  local queue_name="$2"
  shift 2
  local specs=("$@")
  local spec gpu dataset method regis
  for spec in "${specs[@]}"; do
    IFS=: read -r gpu dataset method regis <<< "${spec}"
    if ! run_train_wait "${stage}" "${gpu}" "${dataset}" "${method}" "${regis}"; then
      return 1
    fi
    if ! run_eval_wait "${stage}" "${gpu}" "${dataset}" "${method}" "${regis}"; then
      return 1
    fi
  done
}

run_serial_queues_stage_wait() {
  local stage="$1"
  shift
  local queues=("$@")
  local pids=()
  local queue_name specs pid

  for queue_name in "${queues[@]}"; do
    IFS='|' read -r queue_name specs <<< "${queue_name}"
    # shellcheck disable=SC2086
    run_queue_wait "${stage}" "${queue_name}" ${specs} &
    pid=$!
    pids+=("${pid}")
    echo "${pid}" > "${PID_DIR}/${stage}_${queue_name}_queue.pid"
  done

  local rc=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || rc=1
  done
  if [[ "${rc}" -ne 0 ]]; then
    log "stage=${stage} failed in one or more queues; stop before parsing/next stage"
    return "${rc}"
  fi
  if ! parse_stage_results "${stage}"; then
    log "stage=${stage} produced zero parsed results; stop before next stage"
    return 1
  fi
  return "${rc}"
}

main() {
  : > "${SUMMARY}"
  log "supervisor start tag=${TAG}"
  {
    echo "[v3AQ baseline read]"
    echo "ScanNet200 ECCS-lite impl0 regis1: HM=0.4387 Base=0.6804 Novel=0.3237"
    echo "ScanNet++  ECCS-lite impl0 regis1: HM=0.3153 Base=0.5962 Novel=0.2143"
    echo "Decision: impl0 did not beat stable v3J/v3U references; move to candidate-fusion/stability stage."
  } >> "${SUMMARY}"

  if ! run_serial_queues_stage_wait "stage2_v3v_regis1_regis3" \
    "gpu6_scannet200|6:scannet200:v3v:regis1 6:scannet200:v3v:regis3" \
    "gpu7_scannetpp|7:scannetpp:v3v:regis1 7:scannetpp:v3v:regis3"; then
    log "stage2 failed; supervisor exits without launching later stages"
    exit 1
  fi

  log "stage2 complete; proceeding to stage3 region/component-consensus lightweight branch"
  if ! run_serial_queues_stage_wait "stage3_region_regis1" \
    "gpu6_scannet200|6:scannet200:region:regis1" \
    "gpu7_scannetpp|7:scannetpp:region:regis1"; then
    log "stage3 failed; supervisor exits without launching full5"
    exit 1
  fi

  log "stage3 complete; submitting stage4 full5 and then stopping supervision"
  # Stage4 is intentionally launched without waiting. User will inspect full5 and wake Codex.
  bash "${ROOT}/scripts/run_v3as_full5_after_v3ar_gpu67_20260522.sh" "${TAG}_stage4_full5" &
  local full5_pid=$!
  echo "${full5_pid}" > "${PID_DIR}/stage4_full5_launcher.pid"
  log "stage4 full5 submitted pid=${full5_pid}; supervisor exits here by design"
}

main "$@"
