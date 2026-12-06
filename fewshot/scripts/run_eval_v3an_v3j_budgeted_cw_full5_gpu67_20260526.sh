#!/usr/bin/env bash
set -u

TAG="${1:-eval_v3an_v3j_budgeted_cw_full5_gpu67_20260526_run1}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_lphr_regis1.py"
LOG_DIR="${ROOT}/logs/eval_v3an_v3j_budgeted_cw_full5"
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

parse_result() {
  local logfile="$1"
  "${PY}" - "$logfile" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path, errors="ignore").read() if path else ""
patterns = [
    re.compile(r"Val result: mIoU/Base/Novel/HM/mAcc/allAcc ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)"),
    re.compile(r"Eval result: Final mIoU: ([0-9.]+), BASE: ([0-9.]+), NOVEL: ([0-9.]+), hm_mIoU: ([0-9.]+)"),
]
for pat in patterns:
    matches = pat.findall(text)
    if matches:
        m = matches[-1]
        if len(m) == 6:
            print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]} mAcc={m[4]} allAcc={m[5]}")
        else:
            print(f"mIoU={m[0]} Base={m[1]} Novel={m[2]} HM={m[3]}")
        break
else:
    print("NO_RESULT")
PY
}

make_budgeted_bias_file() {
  local diag_json="$1"
  local scale="$2"
  local cap="$3"
  local top_k="$4"
  local avg_budget="$5"
  local out_json="$6"
  "${PY}" - "$diag_json" "$scale" "$cap" "$top_k" "$avg_budget" "$out_json" <<'PY'
import json
import sys

diag_path, scale, cap, top_k, avg_budget, out_path = sys.argv[1:7]
scale = float(scale)
cap = float(cap)
top_k = int(top_k)
avg_budget = float(avg_budget)
diag = json.load(open(diag_path, encoding="utf-8"))
rows = diag["class_rows"]
raw = []
for idx, row in enumerate(rows):
    margin = row.get("support_true_minus_base_margin")
    margin = 0.0 if margin is None else float(margin)
    raw.append((max(0.0, -margin) * scale, idx))

keep = {idx for _, idx in sorted(raw, reverse=True)[:top_k]}
bias = []
for value, idx in raw:
    if idx not in keep:
        bias.append(0.0)
    else:
        bias.append(min(value, cap))

total_budget = avg_budget * max(len(bias), 1)
current = sum(bias)
if current > total_budget > 0:
    shrink = total_budget / current
    bias = [x * shrink for x in bias]

json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(
    json.dumps(
        {
            "out": out_path,
            "active": sum(1 for x in bias if x > 0),
            "sum": round(sum(bias), 6),
            "max": round(max(bias) if bias else 0.0, 6),
        },
        ensure_ascii=False,
    )
)
PY
}

run_one_split() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local scale="$4"
  local cap="$5"
  local top_k="$6"
  local avg_budget="$7"
  local budget_tag="$8"
  local stem="${dataset}_k5_rcpl_cqg_v3_base_singleton_guard_${split}_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
  local config="exp/${dataset}/${stem}/config.py"
  local weight="exp/${dataset}/${stem}/model/${split}_model_last.pth"
  local diag_json="${LOG_DIR}/${dataset}_${split}_${TAG}.diag.json"
  local diag_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.diag.out"
  local bias_file="${LOG_DIR}/${dataset}_${split}_${TAG}_${budget_tag}.bias.json"
  local save_path="exp/${dataset}/${dataset}_k5_v3an_v3j_budgeted_cw_${split}_${TAG}_${budget_tag}_direct_bs12"
  local eval_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}_${budget_tag}.eval.out"

  if [[ ! -f "${config}" || ! -f "${weight}" ]]; then
    echo "${dataset} ${split} missing config_or_weight config=${config} weight=${weight}" >> "${SUMMARY}"
    return 1
  fi

  if [[ ! -f "${diag_json}" ]]; then
    log "diagnose launch dataset=${dataset} split=${split} gpu=${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${DIAG}" \
      --config-file "${config}" \
      --weight "${weight}" \
      --output "${diag_json}" \
      --regis-key "${split}" \
      --max-val-batches 80 \
      --num-worker 4 \
      --device cuda \
      > "${diag_out}" 2>&1
    local diag_rc=$?
    log "diagnose finish dataset=${dataset} split=${split} gpu=${gpu} rc=${diag_rc}"
    if [[ "${diag_rc}" -ne 0 ]]; then
      echo "${dataset} ${split} diagnose rc=${diag_rc} :: ${diag_out}" >> "${SUMMARY}"
      return "${diag_rc}"
    fi
  fi

  make_budgeted_bias_file "${diag_json}" "${scale}" "${cap}" "${top_k}" "${avg_budget}" "${bias_file}" >> "${SUP_LOG}" 2>&1
  log "eval launch dataset=${dataset} split=${split} gpu=${gpu} budget=${budget_tag} save_path=${save_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" tools/test.py \
    --config-file "${config}" \
    --num-gpus 1 \
    --options \
    save_path="${save_path}" \
    weight="${weight}" \
    eval_novel_logit_bias_file="${bias_file}" \
    test_pred_on_cpu=True \
    batch_size_test=1 \
    > "${eval_out}" 2>&1
  local eval_rc=$?
  log "eval finish dataset=${dataset} split=${split} gpu=${gpu} budget=${budget_tag} rc=${eval_rc}"
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${split} ${budget_tag} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_queue() {
  local gpu="$1"
  shift
  local pairs=("$@")
  local rc=0
  local budgets=(
    "s0p50_cap0p80_top2_avg0p08 0.50 0.80 2 0.08"
    "s0p50_cap0p80_top3_avg0p08 0.50 0.80 3 0.08"
  )
  for pair in "${pairs[@]}"; do
    local dataset="${pair%%:*}"
    local split="${pair##*:}"
    for budget in "${budgets[@]}"; do
      read -r budget_tag scale cap top_k avg_budget <<< "${budget}"
      run_one_split "${dataset}" "${split}" "${gpu}" "${scale}" "${cap}" "${top_k}" "${avg_budget}" "${budget_tag}"
      rc=$?
      if [[ "${rc}" -ne 0 ]]; then
        return "${rc}"
      fi
    done
  done
  return 0
}

append_aggregate() {
  "${PY}" - "${SUMMARY}" <<'PY'
from __future__ import annotations

import re
import sys
from collections import defaultdict

summary = sys.argv[1]
text = open(summary, encoding="utf-8", errors="ignore").read()
pat = re.compile(
    r"^(scannet200|scannetpp)\s+(regis\d)\s+(\S+)\s+test\s+"
    r"mIoU=([0-9.]+)\s+Base=([0-9.]+)\s+Novel=([0-9.]+)\s+HM=([0-9.]+)",
    re.M,
)
groups = defaultdict(list)
for m in pat.finditer(text):
    row = {
        "dataset": m.group(1),
        "split": m.group(2),
        "budget": m.group(3),
        "mIoU": float(m.group(4)),
        "Base": float(m.group(5)),
        "Novel": float(m.group(6)),
        "HM": float(m.group(7)),
    }
    groups[(row["dataset"], row["budget"])].append(row)

with open(summary, "a", encoding="utf-8") as f:
    f.write("\n[aggregate]\n")
    for key in sorted(groups):
        vals = groups[key]
        if len(vals) != 5:
            f.write(f"{key[0]} {key[1]} incomplete n={len(vals)}\n")
            continue
        f.write(
            f"{key[0]} {key[1]} "
            f"mIoU={sum(v['mIoU'] for v in vals)/5:.4f} "
            f"Base={sum(v['Base'] for v in vals)/5:.4f} "
            f"Novel={sum(v['Novel'] for v in vals)/5:.4f} "
            f"HM={sum(v['HM'] for v in vals)/5:.4f} "
            f"minHM={min(v['HM'] for v in vals):.4f} "
            f"maxHM={max(v['HM'] for v in vals):.4f}\n"
        )
PY
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; A1 budgeted eval-only class-wise bias full5; no training; mixed two queues per GPU; bs unchanged"

(
  run_queue 6 scannet200:regis1 scannet200:regis3 scannet200:regis5
) &
pid6_200=$!
echo "${pid6_200}" > "${PID_DIR}/gpu6_scannet200_eval.pid"

(
  run_queue 6 scannetpp:regis2 scannetpp:regis4
) &
pid6_pp=$!
echo "${pid6_pp}" > "${PID_DIR}/gpu6_scannetpp_eval.pid"

(
  run_queue 7 scannet200:regis2 scannet200:regis4
) &
pid7_200=$!
echo "${pid7_200}" > "${PID_DIR}/gpu7_scannet200_eval.pid"

(
  run_queue 7 scannetpp:regis1 scannetpp:regis3 scannetpp:regis5
) &
pid7_pp=$!
echo "${pid7_pp}" > "${PID_DIR}/gpu7_scannetpp_eval.pid"

rc=0
for pid in "${pid6_200}" "${pid6_pp}" "${pid7_200}" "${pid7_pp}"; do
  wait "${pid}"
  cur=$?
  if [[ "${cur}" -ne 0 && "${rc}" -eq 0 ]]; then
    rc="${cur}"
  fi
done

append_aggregate

log "finish tag=${TAG} rc=${rc}"
finish_with_status "${rc}"
