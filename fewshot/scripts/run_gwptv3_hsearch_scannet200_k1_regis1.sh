#!/usr/bin/env bash
set -euo pipefail

ROOT="/duqifei/duqifei/fewshot"
REPO="${ROOT}/gfs-vl-rcpl-incremental-exp"
OUT="${ROOT}/results/gw_ptv3_libra_compare_20260627"
LOG_DIR="${OUT}/logs"
PY="/duqifei/duqifei/.conda/envs/pointcept/bin/python"
BACKBONE="${ROOT}/exp/scannet200/ptv3_bk/model/model_best.pth"
DATASET="scannet200"
SHOT="1"
SPLIT="regis1"
RUN_DATE="20260629"

mkdir -p "${LOG_DIR}" "${OUT}/configs_snapshot" "${REPO}/exp/${DATASET}/gwptv3_artifacts"
cd "${REPO}"

TASKS=("$@")
if [[ "${#TASKS[@]}" -eq 0 ]]; then
  TASKS=("100:4" "150:5" "180:6" "250:7")
fi
TASKS_JOINED="$(IFS=';'; echo "${TASKS[*]}")"

make_config() {
  local H="$1"
  local config="configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_gwptv3_h${H}_formal.py"
  cat > "${config}" <<PY
_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

train = dict(type="GFS_VL_Trainer")
test = dict(type="GFSSemSegTester")

model = dict(
    type="GWPTv3RegisTrainSegmentor",
    gw_artifact_path="./exp/scannet200/gwptv3_artifacts/k1_${SPLIT}_H${H}.pt",
    gw_enable_gsr=True,
    gw_enable_gp=True,
    gw_enable_gcr=True,
    gw_tau=0.07,
    gw_alpha=0.15,
    gw_min_scale=0.85,
    gw_max_scale=1.15,
)

k_shot = 1
regis_train_list = ["${SPLIT}"]
batch_size = 12
batch_size_val = 1
batch_size_test = 1
num_worker = 0
epoch = 20
eval_epoch = 20
enable_amp = True
load_strict = False
find_unused_parameters = False
PY
  echo "${config}"
}

for spec in "${TASKS[@]}"; do
  if [[ "${spec}" == *:* ]]; then
    H="${spec%%:*}"
    GPU="${spec##*:}"
  else
    read -r H GPU <<<"${spec}"
  fi
  CONFIG="$(make_config "${H}")"
  ARTIFACT="${REPO}/exp/${DATASET}/gwptv3_artifacts/k1_${SPLIT}_H${H}.pt"
  TAG="gwptv3_${DATASET}_k${SHOT}_${SPLIT}_H${H}_full_${RUN_DATE}_run1"
  SAVE_PATH="${REPO}/exp/${DATASET}/${TAG}"
  cp "${REPO}/${CONFIG}" "${OUT}/configs_snapshot/${TAG}.py"

  echo "[artifact] dataset=${DATASET} shot=${SHOT} split=${SPLIT} H=${H} gpu=${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" tools/build_gw_ptv3_artifact.py \
    --config-file "${CONFIG}" \
    --output "${ARTIFACT}" \
    --regis "${SPLIT}" \
    --h "${H}" \
    --max-points 250000 \
    --num-worker 0 \
    --options \
      save_path="${SAVE_PATH}_artifact_build" \
      backbone_weight="${BACKBONE}" \
      batch_size=12 \
      batch_size_val=1 \
      batch_size_test=1 \
      num_worker=0 \
      "regis_train_list=[${SPLIT}]" \
      "model.gw_artifact_path=${ARTIFACT}" \
    > "${LOG_DIR}/${TAG}.artifact.out" 2>&1

  CMD=(env PYTHONPATH="${REPO}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" tools/train.py \
    --config-file "${CONFIG}" \
    --num-gpus 1 \
    --options \
      save_path="${SAVE_PATH}" \
      backbone_weight="${BACKBONE}" \
      batch_size=12 \
      batch_size_val=1 \
      batch_size_test=1 \
      num_worker=0 \
      "regis_train_list=[${SPLIT}]" \
      "model.gw_artifact_path=${ARTIFACT}")
  printf '%q ' "${CMD[@]}" > "${LOG_DIR}/${TAG}.cmd"
  echo >> "${LOG_DIR}/${TAG}.cmd"
  nohup "${CMD[@]}" > "${LOG_DIR}/${TAG}.train.out" 2>&1 &
  PID=$!
  echo "${PID}" > "${LOG_DIR}/${TAG}.pid"
  echo "launched ${TAG} pid=${PID} gpu=${GPU}"
done

GWPTV3_TASKS="${TASKS_JOINED}" "${PY}" - <<'PY'
import json
import os
import subprocess
import sys
import time

items = []
for raw in os.environ.get("GWPTV3_TASKS", "").split(";"):
    raw = raw.strip()
    if not raw:
        continue
    if ":" in raw:
        h, gpu = raw.split(":", 1)
    else:
        h, gpu = raw.split()
    items.append((h, gpu))

log_dir = "/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/logs"
repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
dataset = "scannet200"
shot = "1"
split = "regis1"
run_date = "20260629"
state = {h: {"iter": False, "gpu": False} for h, _ in items}

def tail(path):
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()[-20000:]
    except OSError:
        return ""

start = time.time()
while time.time() - start < 900:
    all_ok = True
    for h, gpu in items:
        tag = f"gwptv3_{dataset}_k{shot}_{split}_H{h}_full_{run_date}_run1"
        try:
            with open(os.path.join(log_dir, tag + ".pid")) as f:
                pid = f.read().strip()
        except OSError:
            pid = ""
        alive = bool(pid and subprocess.run(["ps", "-p", pid, "-o", "pid="], text=True, capture_output=True).stdout.strip())
        text = tail(os.path.join(log_dir, tag + ".train.out"))
        text += tail(os.path.join(repo, "exp", dataset, tag, "train.log"))
        if "CUDA out of memory" in text or "OutOfMemoryError" in text or "out of memory" in text.lower():
            print(json.dumps({"state": "oom", "tag": tag, "tail": text[-4000:]}, ensure_ascii=False))
            sys.exit(2)
        if "Traceback" in text or "ModuleNotFoundError" in text:
            print(json.dumps({"state": "error", "tag": tag, "tail": text[-4000:]}, ensure_ascii=False))
            sys.exit(3)
        if "Train:" in text and ("loss:" in text or "Lr:" in text):
            state[h]["iter"] = True
        gpu_out = subprocess.run(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
        ).stdout.strip()
        if gpu_out:
            parts = [p.strip() for p in gpu_out.split(",")]
            try:
                if int(parts[0]) > 1024 or int(parts[1]) > 0:
                    state[h]["gpu"] = True
            except Exception:
                pass
        if not alive:
            print(json.dumps({"state": "exited_before_startup_complete", "tag": tag, "tail": text[-4000:]}, ensure_ascii=False))
            sys.exit(4)
        all_ok = all_ok and state[h]["iter"] and state[h]["gpu"]
    if all_ok:
        print(json.dumps({"state": "started", "tasks": state}, ensure_ascii=False))
        break
    time.sleep(15)
else:
    print(json.dumps({"state": "startup_timeout", "tasks": state}, ensure_ascii=False))
    sys.exit(5)
PY

echo "all GW-PTv3 tasks confirmed; waiting"
GWPTV3_TASKS="${TASKS_JOINED}" "${PY}" - <<'PY'
import os
import subprocess
import sys
import time

items = []
for raw in os.environ.get("GWPTV3_TASKS", "").split(";"):
    raw = raw.strip()
    if raw:
        if ":" in raw:
            h, gpu = raw.split(":", 1)
        else:
            h, gpu = raw.split()
        items.append((h, gpu))

log_dir = "/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627/logs"
repo = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp"
dataset = "scannet200"
shot = "1"
split = "regis1"
run_date = "20260629"

while True:
    alive = []
    for h, _ in items:
        tag = f"gwptv3_{dataset}_k{shot}_{split}_H{h}_full_{run_date}_run1"
        with open(os.path.join(log_dir, tag + ".pid")) as f:
            pid = f.read().strip()
        text = ""
        for path in [
            os.path.join(log_dir, tag + ".train.out"),
            os.path.join(repo, "exp", dataset, tag, "train.log"),
        ]:
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="ignore") as f:
                    text += f.read()[-20000:]
        if "CUDA out of memory" in text or "OutOfMemoryError" in text or "out of memory" in text.lower() or "Traceback" in text:
            print("ERROR", tag)
            print(text[-4000:])
            sys.exit(2)
        if subprocess.run(["ps", "-p", pid, "-o", "pid="], text=True, capture_output=True).stdout.strip():
            alive.append(h)
    gpu = subprocess.run(
        ["nvidia-smi", "--id=4,5,6,7", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
    ).stdout.strip()
    print(time.strftime("%F %T"), "alive_H=", alive, "gpu=", gpu.replace("\n", "; "), flush=True)
    if not alive:
        break
    time.sleep(120)
PY

for spec in "${TASKS[@]}"; do
  if [[ "${spec}" == *:* ]]; then
    H="${spec%%:*}"
  else
    read -r H _ <<<"${spec}"
  fi
  TAG="gwptv3_${DATASET}_k${SHOT}_${SPLIT}_H${H}_full_${RUN_DATE}_run1"
  EXP="${REPO}/exp/${DATASET}/${TAG}"
  if [[ -f "${EXP}/model/${SPLIT}_model_last.pth" ]] && grep -q 'Eval result: Final' "${EXP}/train.log"; then
    echo 0 > "${LOG_DIR}/${TAG}.status"
  else
    echo 1 > "${LOG_DIR}/${TAG}.status"
  fi
done
