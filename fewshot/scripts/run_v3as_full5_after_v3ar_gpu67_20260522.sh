#!/usr/bin/env bash
set -u

TAG="${1:-v3as_full5_after_v3ar_gpu67_20260522}"
ROOT="/duqifei/duqifei/fewshot"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
LOG_DIR="${ROOT}/logs/v3as_full5_after_v3ar"
RCPL_REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OFFICIAL_REPO="${ROOT}/gfs-vl-official"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
CONFIG="semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3v_candidate_ema_cache"
SLUG="candidate_fusion_v3v"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${ROOT}" || exit 1
export PYTHONPATH="${RCPL_REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

log() {
  echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/v3as_${TAG}.log"
}

resolve_init() {
  local dataset="$1"
  local regis="$2"
  local candidates=()
  if [[ "${dataset}" == "scannet200" ]]; then
    case "${regis}" in
      regis1) candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_regis1_20260509_attempt01_bs12_chunk32768/model/regis1_model_last.pth") ;;
      regis2) candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis2_20260509_attempt01_bs12_chunk32768/model/regis2_model_last.pth") ;;
      regis3) candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis3_20260509_attempt01_bs12_chunk32768/model/regis3_model_last.pth") ;;
      regis4) candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis4_20260509_attempt01_bs12_chunk32768/model/regis4_model_last.pth") ;;
      regis5) candidates=("${RCPL_REPO}/exp/scannet200/scannet200_k5_rcpl_incremental_lossfix_beta01_gpu1_chain_orderfix_regis5_20260509_attempt15_bs12_chunk32768/model/regis5_model_last.pth") ;;
    esac
  else
    candidates=(
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_chain_orderfix_${regis}_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
      "${OFFICIAL_REPO}/exp/scannetpp/scannetpp_k5_baseline_original_gpu1_${regis}_orderfix_20260509_attempt01_bs12_chunk32768/model/${regis}_model_last.pth"
    )
  fi
  local item
  for item in "${candidates[@]}"; do
    [[ -f "${item}" ]] && echo "${item}" && return 0
  done
  return 1
}

backbone_for() {
  echo "${ROOT}/exp/${1}/ptv3_bk/model/model_best.pth"
}

run_train_wait() {
  local gpu="$1"
  local dataset="$2"
  local regis="$3"
  local init_from backbone exp_name attempt_dir out pid rc

  init_from="$(resolve_init "${dataset}" "${regis}")" || {
    log "missing init dataset=${dataset} regis=${regis}"
    return 1
  }
  backbone="$(backbone_for "${dataset}")"
  if [[ ! -f "${backbone}" ]]; then
    log "missing backbone dataset=${dataset} path=${backbone}"
    return 1
  fi

  exp_name="${dataset}_k5_rcpl_${SLUG}_${regis}_${TAG}"
  attempt_dir="${RCPL_REPO}/exp/${dataset}/${exp_name}_direct_bs12"
  out="${LOG_DIR}/${SLUG}_${dataset}_${regis}_gpu${gpu}_${TAG}.train.out"
  log "train launch gpu=${gpu} dataset=${dataset} regis=${regis} exp=${exp_name}"
  (
    cd "${RCPL_REPO}" || exit 1
    PYTHONPATH="${RCPL_REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/train.py \
      --config-file "configs/${dataset}/${CONFIG}.py" \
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
  pid=$!
  echo "${pid}" > "${PID_DIR}/${dataset}_${regis}_train.pid"
  wait "${pid}"
  rc=$?
  log "train finish gpu=${gpu} dataset=${dataset} regis=${regis} rc=${rc} pid=${pid}"
  return "${rc}"
}

run_eval_wait() {
  local gpu="$1"
  local dataset="$2"
  local regis="$3"
  local exp_name attempt_dir cfg ckpt out pid rc

  exp_name="${dataset}_k5_rcpl_${SLUG}_${regis}_${TAG}"
  attempt_dir="${RCPL_REPO}/exp/${dataset}/${exp_name}_direct_bs12"
  cfg="${attempt_dir}/config.py"
  ckpt="${attempt_dir}/model/${regis}_model_last.pth"
  out="${LOG_DIR}/${SLUG}_${dataset}_${regis}_gpu${gpu}_${TAG}.eval.out"
  if [[ ! -f "${cfg}" || ! -f "${ckpt}" ]]; then
    log "eval skip missing cfg/ckpt dataset=${dataset} regis=${regis} cfg=${cfg} ckpt=${ckpt}"
    return 1
  fi
  log "eval launch gpu=${gpu} dataset=${dataset} regis=${regis}"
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
  pid=$!
  echo "${pid}" > "${PID_DIR}/${dataset}_${regis}_eval.pid"
  wait "${pid}"
  rc=$?
  log "eval finish gpu=${gpu} dataset=${dataset} regis=${regis} rc=${rc} pid=${pid}"
  return "${rc}"
}

parse_results() {
  "${PY}" - "${RCPL_REPO}" "${TAG}" "${SUMMARY}" <<'PY'
from pathlib import Path
import re
import sys

repo = Path(sys.argv[1])
tag = sys.argv[2]
summary = Path(sys.argv[3])
val_re = re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc\s+([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)/([0-9.\-]+)")
rows = []
for pattern in (f"exp/*/*{tag}*/train.log", f"exp/*/*{tag}*/test.log"):
    for f in repo.glob(pattern):
        text = f.read_text(errors="ignore")
        matches = val_re.findall(text)
        if matches:
            vals = tuple(float(x) for x in matches[-1])
            rows.append((str(f), vals))
with summary.open("w", encoding="utf-8") as w:
    w.write(f"[{tag}] full5 results\n")
    for path, vals in sorted(rows):
        w.write(
            f"mIoU={vals[0]:.4f} Base={vals[1]:.4f} Novel={vals[2]:.4f} "
            f"HM={vals[3]:.4f} mAcc={vals[4]:.4f} allAcc={vals[5]:.4f} :: {path}\n"
        )
print(f"parsed {len(rows)} result lines for {tag}")
PY
}

run_queue() {
  local gpu="$1"
  local dataset="$2"
  shift 2
  local regis
  for regis in "$@"; do
    if ! run_train_wait "${gpu}" "${dataset}" "${regis}"; then
      log "queue stop after train failure gpu=${gpu} dataset=${dataset} regis=${regis}"
      return 1
    fi
    if ! run_eval_wait "${gpu}" "${dataset}" "${regis}"; then
      log "queue stop after eval failure gpu=${gpu} dataset=${dataset} regis=${regis}"
      return 1
    fi
  done
}

main() {
  log "stage4 full5 launch tag=${TAG}; GPU6 ScanNet200 full5; GPU7 ScanNet++ full5"
  run_queue 6 scannet200 regis1 regis2 regis3 regis4 regis5 &
  local pid200=$!
  echo "${pid200}" > "${PID_DIR}/stage4_scannet200_queue.pid"

  run_queue 7 scannetpp regis1 regis2 regis3 regis4 regis5 &
  local pidpp=$!
  echo "${pidpp}" > "${PID_DIR}/stage4_scannetpp_queue.pid"

  local rc=0
  wait "${pid200}" || rc=1
  wait "${pidpp}" || rc=1
  parse_results
  log "stage4 full5 queues finished rc=${rc}"
  return "${rc}"
}

main "$@"
