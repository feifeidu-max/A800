#!/usr/bin/env bash
set -u

TAG="${1:-route13_p1b_dynamic_budget_cw_lowtail_dBAB_20260528}"
ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
DIAG="${ROOT}/scripts/diagnose_lphr_regis1.py"
LOG_DIR="${ROOT}/logs/route13_p1b_dynamic_budget_cw_lowtail"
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

text = open(sys.argv[1], errors="ignore").read() if sys.argv[1] else ""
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

make_dynamic_budget_bias_file() {
  local diag_json="$1"
  local cfg_tag="$2"
  local out_json="$3"
  "${PY}" - "$diag_json" "$cfg_tag" "$out_json" <<'PY'
import json
import sys

diag_path, cfg_tag, out_path = sys.argv[1:4]
diag = json.load(open(diag_path, encoding="utf-8"))
rows = diag["class_rows"]
val = diag.get("val_logit_summary", {})
margin_p50 = float(val.get("novel_minus_base_margin_p50", 0.0))
base_win = float(val.get("base_win_ratio", 0.0))
neg_count = sum(
    1
    for row in rows
    if float(row.get("support_true_minus_base_margin") or 0.0) < 0.0
)

if cfg_tag == "dB_A":
    scale, cap, avg_budget = 0.50, 0.80, 0.08
    top_k = 3 if neg_count >= 5 else 2
elif cfg_tag == "dB_B":
    scale, cap, avg_budget = 0.50, 0.60, 0.06
    top_k = 4 if neg_count >= 5 else 2
elif cfg_tag == "dB_C":
    scale, cap, avg_budget = 0.35, 0.80, 0.08
    top_k = 2 if base_win > 0.76 else 3
elif cfg_tag == "dB_D":
    scale, cap, avg_budget = 0.25, 0.50, 0.05
    top_k = 3 if margin_p50 < 0 else 1
else:
    raise ValueError(cfg_tag)

raw = []
for idx, row in enumerate(rows):
    margin = float(row.get("support_true_minus_base_margin") or 0.0)
    raw.append((min(max(0.0, -margin) * scale, cap), idx, margin))

keep = {idx for value, idx, _ in sorted(raw, reverse=True)[:top_k] if value > 0}
bias = [value if idx in keep else 0.0 for value, idx, _ in raw]
total_budget = avg_budget * max(len(bias), 1)
current = sum(bias)
if current > total_budget > 0:
    shrink = total_budget / current
    bias = [x * shrink for x in bias]

json.dump(bias, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps({
    "cfg": cfg_tag,
    "out": out_path,
    "active": sum(1 for x in bias if x > 0),
    "sum": round(sum(bias), 6),
    "max": round(max(bias) if bias else 0.0, 6),
    "neg_count": neg_count,
    "top_k": top_k,
    "base_win": round(base_win, 6),
    "margin_p50": round(margin_p50, 6),
}, ensure_ascii=False))
PY
}

run_one_split() {
  local dataset="$1"
  local split="$2"
  local gpu="$3"
  local cfg_tag="$4"
  local stem="${dataset}_k5_rcpl_cqg_v3_base_singleton_guard_${split}_v3an_full5_v3j_vs_v3u_dual_dataset_20260521_attempt01_bs12_chunk32768"
  local config="exp/${dataset}/${stem}/config.py"
  local weight="exp/${dataset}/${stem}/model/${split}_model_last.pth"
  local diag_json="${LOG_DIR}/${dataset}_${split}_${TAG}.diag.json"
  local diag_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}.diag.out"
  local bias_file="${LOG_DIR}/${dataset}_${split}_${TAG}_${cfg_tag}.bias.json"
  local save_path="exp/${dataset}/${dataset}_k5_route13_p1b_dynamic_budget_cw_${split}_${TAG}_${cfg_tag}_direct_bs12"
  local eval_out="${LOG_DIR}/${dataset}_${split}_gpu${gpu}_${TAG}_${cfg_tag}.eval.out"

  if [[ ! -f "${config}" || ! -f "${weight}" ]]; then
    echo "${dataset} ${split} ${cfg_tag} missing config_or_weight config=${config} weight=${weight}" >> "${SUMMARY}"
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

  make_dynamic_budget_bias_file "${diag_json}" "${cfg_tag}" "${bias_file}" >> "${SUP_LOG}" 2>&1
  log "eval launch dataset=${dataset} split=${split} gpu=${gpu} cfg=${cfg_tag} save_path=${save_path}"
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
  log "eval finish dataset=${dataset} split=${split} gpu=${gpu} cfg=${cfg_tag} rc=${eval_rc}"
  local result
  result="$(parse_result "${save_path}/test.log")"
  echo "${dataset} ${split} ${cfg_tag} test ${result} :: ${save_path}/test.log" >> "${SUMMARY}"
  return "${eval_rc}"
}

run_queue() {
  local gpu="$1"
  shift
  local pairs=("$@")
  local cfgs=("dB_A" "dB_B")
  local rc=0
  for pair in "${pairs[@]}"; do
    local dataset="${pair%%:*}"
    local split="${pair##*:}"
    for cfg_tag in "${cfgs[@]}"; do
      run_one_split "${dataset}" "${split}" "${gpu}" "${cfg_tag}"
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
import re, sys
from collections import defaultdict

summary = sys.argv[1]
text = open(summary, encoding="utf-8", errors="ignore").read()
pat = re.compile(
    r"^(scannet200|scannetpp)\s+(regis\d)\s+(dB_[AB])\s+test\s+"
    r"mIoU=([0-9.]+)\s+Base=([0-9.]+)\s+Novel=([0-9.]+)\s+HM=([0-9.]+)",
    re.M,
)
groups = defaultdict(list)
for m in pat.finditer(text):
    row = {
        "dataset": m.group(1),
        "split": m.group(2),
        "cfg": m.group(3),
        "mIoU": float(m.group(4)),
        "Base": float(m.group(5)),
        "Novel": float(m.group(6)),
        "HM": float(m.group(7)),
    }
    groups[(row["dataset"], row["cfg"])].append(row)
with open(summary, "a", encoding="utf-8") as f:
    f.write("\n[lowtail_aggregate]\n")
    for (dataset, cfg), vals in sorted(groups.items()):
        f.write(
            f"{dataset} {cfg} n={len(vals)} "
            f"mIoU={sum(v['mIoU'] for v in vals)/len(vals):.4f} "
            f"Base={sum(v['Base'] for v in vals)/len(vals):.4f} "
            f"Novel={sum(v['Novel'] for v in vals)/len(vals):.4f} "
            f"HM={sum(v['HM'] for v in vals)/len(vals):.4f} "
            f"splits={','.join(v['split'] for v in vals)}\n"
        )
PY
}

finish_with_status() {
  local rc="$1"
  echo "${rc}" > "${DONE_MARK}"
  log "done marker written rc=${rc} path=${DONE_MARK}"
  exit "${rc}"
}

log "start tag=${TAG}; Route13 P1-B dynamic_budget_CW lowtail eval-only; no training"

(
  run_queue 6 scannet200:regis1 scannetpp:regis4
) &
pid6=$!
echo "${pid6}" > "${PID_DIR}/gpu6_mixed_eval.pid"

(
  run_queue 7 scannet200:regis5 scannetpp:regis5
) &
pid7=$!
echo "${pid7}" > "${PID_DIR}/gpu7_mixed_eval.pid"

rc=0
wait "${pid6}" || rc=$?
wait "${pid7}" || rc=$?
append_aggregate
finish_with_status "${rc}"
