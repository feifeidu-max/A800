#!/usr/bin/env bash
set -u

TAG="${1:-ps_ai_diag_regis13_gpu67_20260526_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_ps_ai_seed_reliability.py"
LOG_DIR="${ROOT}/logs/ps_ai_diag_regis13"
PID_DIR="${LOG_DIR}/pids_${TAG}"
SUMMARY="${LOG_DIR}/summary_${TAG}.txt"
SUP_LOG="${LOG_DIR}/supervisor_${TAG}.out"
DONE_MARK="${LOG_DIR}/done_${TAG}.status"

mkdir -p "${LOG_DIR}" "${PID_DIR}"
cd "${REPO}" || exit 1
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

: > "${SUMMARY}"
: > "${SUP_LOG}"
rm -f "${DONE_MARK}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${SUP_LOG}"
}

summarize_json() {
  local json_file="$1"
  "${PY}" - "${json_file}" <<'PY'
import json
import sys

path = sys.argv[1]
data = json.load(open(path, encoding="utf-8"))
dataset = data["dataset"]
for split, row in data["results"].items():
    g = row["global"]
    r = row["ratios"]
    proto = row["prototype_similarity"]
    ai_sim = row["ai_kept_similarity"]
    print(
        f"{dataset} {split} "
        f"ps_seed={int(g.get('ps_seed_points', 0))} "
        f"ps_seed_cons={r.get('ps_seed_consensus_ratio', 0):.4f} "
        f"ai_fill={int(g.get('ai_filled_points', 0))} "
        f"ai_cons={r.get('ai_consensus_ratio', 0):.4f} "
        f"ps_bg_keep={r.get('ps_bg_keep_ratio', 0):.4f} "
        f"ai_per_bg={r.get('ai_fill_per_bg_point', 0):.4f} "
        f"proto_p10={proto.get('p10')} proto_p50={proto.get('p50')} "
        f"ai_sim_p10={ai_sim.get('p10')} ai_sim_p50={ai_sim.get('p50')} "
        f"json={path}"
    )
    bad_seed = []
    for cls in row.get("class_rows", []):
        raw = cls.get("raw_bg_points", 0)
        kept = cls.get("ps_kept_bg_points", 0)
        if raw <= 0 or kept <= 0:
            continue
        cons = cls.get("seed_consensus_ratio", 0)
        if cons < 0.50 and kept >= 50:
            bad_seed.append((kept, cons, cls.get("class_id"), cls.get("class_name")))
    bad_seed = sorted(bad_seed, reverse=True)[:8]
    if bad_seed:
        print(
            f"{dataset} {split} low_seed_consensus_classes="
            + "; ".join(f"{cid}:{name}:kept={int(kept)}:cons={cons:.3f}" for kept, cons, cid, name in bad_seed)
        )
PY
}

run_one() {
  local dataset="$1"
  local gpu="$2"
  local config="configs/${dataset}/semseg-pt-v3m1-0-gfsregistrain_k5.py"
  local out_json="${LOG_DIR}/ps_ai_diag_${dataset}_regis1_regis3_${TAG}.json"
  local out_log="${LOG_DIR}/${dataset}_gpu${gpu}_${TAG}.out"
  local save_path="exp/${dataset}/ps_ai_diag_${TAG}_${dataset}"

  log "diag launch dataset=${dataset} gpu=${gpu} output=${out_json}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${DIAG}" \
    --config-file "${config}" \
    --dataset "${dataset}" \
    --splits regis1 regis3 \
    --ps-thresh 0.55 \
    --max-train-batches 60 \
    --num-worker 4 \
    --batch-size 4 \
    --save-path "${save_path}" \
    --output "${out_json}" \
    > "${out_log}" 2>&1
  local rc=$?
  log "diag finish dataset=${dataset} gpu=${gpu} rc=${rc}"
  if [[ "${rc}" -ne 0 ]]; then
    echo "${dataset} diag rc=${rc} :: ${out_log}" >> "${SUMMARY}"
    return "${rc}"
  fi
  summarize_json "${out_json}" >> "${SUMMARY}"
  return 0
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; B0 PS/AI seed reliability diagnostic; ScanNet200 GPU6; ScanNet++ GPU7"

(
  run_one scannet200 6
) &
pid200=$!
echo "${pid200}" > "${PID_DIR}/scannet200_queue.pid"

(
  run_one scannetpp 7
) &
pidpp=$!
echo "${pidpp}" > "${PID_DIR}/scannetpp_queue.pid"

wait "${pid200}"
rc200=$?
wait "${pidpp}"
rcpp=$?

log "finish tag=${TAG} rc200=${rc200} rcpp=${rcpp}"
if [[ "${rc200}" -ne 0 ]]; then
  finish_with_status "${rc200}"
fi
finish_with_status "${rcpp}"
