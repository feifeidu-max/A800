#!/usr/bin/env bash
# Launch exactly three independent F2-anchor screens: r1@GPU0, r2@GPU1, r3@GPU2.
# It refuses incomplete/no-leak target packages and never overwrites an exp dir.

set -euo pipefail

ROOT="/duqifei/duqifei/fewshot/HOP3D"
PYTHON_BIN="${PYTHON_BIN:-/duqifei/duqifei/.conda/envs/pointcept/bin/python}"
RUN_TAG="dualteach_f2_anchor_isb_single_gpu_20260821"
TARGET_ROOT="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4"
TRAIN_ROOT="${ROOT}/data/ScanNet200/train"
LOG_ROOT="${ROOT}/dual_teacher_v4/launch_logs/${RUN_TAG}"
MAX_IDLE_MIB="${MAX_IDLE_MIB:-64}"
DRY_RUN="${DRY_RUN:-0}"

cd "${ROOT}"

fail() {
    echo "F2 launch refused: $*" >&2
    exit 2
}

for gpu in 0 1 2; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d '[:space:]')"
    [[ "${used}" =~ ^[0-9]+$ ]] || fail "cannot parse GPU ${gpu} memory usage: ${used}"
    (( used <= MAX_IDLE_MIB )) || fail "GPU ${gpu} is occupied (${used} MiB > ${MAX_IDLE_MIB} MiB)"
done

for regis in 1 2 3; do
    target_dir="${TARGET_ROOT}/f2_anchor_isb_regis${regis}"
    "${PYTHON_BIN}" "${ROOT}/dual_teacher_v4/verify_dual_teacher_targets_v4.py" \
        --scene-root "${TRAIN_ROOT}" \
        --target-dir "${target_dir}" \
        --manifest "${target_dir}/manifest.json" \
        || fail "regis${regis} target package is not ready"
done

for spec in "1:0" "2:1" "3:2"; do
    regis="${spec%%:*}"
    exp_dir="${ROOT}/exp/scannet200/dualteach_f2_anchor_isb_k5_regis${regis}_single_gpu_20260821"
    config="${ROOT}/dual_teacher_v4/configs/f2_anchor_single_gpu_regis${regis}.py"
    [[ -f "${config}" ]] || fail "missing config: ${config}"
    [[ ! -e "${exp_dir}" ]] || fail "refusing to overwrite existing experiment: ${exp_dir}"
done

mkdir -p "${LOG_ROOT}"

if [[ "${DRY_RUN}" == "1" ]]; then
    for spec in "1:0" "2:1" "3:2"; do
        regis="${spec%%:*}"
        gpu="${spec##*:}"
        echo "DRY RUN: regis${regis} -> GPU ${gpu}"
    done
    exit 0
fi

## Build all immutable source snapshots before any process is started.
for regis in 1 2 3; do
    exp_dir="${ROOT}/exp/scannet200/dualteach_f2_anchor_isb_k5_regis${regis}_single_gpu_20260821"
    mkdir -p "${exp_dir}/model" "${exp_dir}/code"
    cp -a "${ROOT}/tools" "${ROOT}/pointcept" "${ROOT}/dual_teacher_v4" "${exp_dir}/code/"
done

for spec in "1:0" "2:1" "3:2"; do
    regis="${spec%%:*}"
    gpu="${spec##*:}"
    exp_dir="${ROOT}/exp/scannet200/dualteach_f2_anchor_isb_k5_regis${regis}_single_gpu_20260821"
    config="${ROOT}/dual_teacher_v4/configs/f2_anchor_single_gpu_regis${regis}.py"
    log="${LOG_ROOT}/regis${regis}.log"
    pid_file="${LOG_ROOT}/regis${regis}.pid"
    setsid env \
        CUDA_VISIBLE_DEVICES="${gpu}" \
        PYTHONPATH="${exp_dir}/code:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON_BIN}" -u "${exp_dir}/code/tools/train.py" \
        --num-gpus 1 \
        --config-file "${config}" \
        >"${log}" 2>&1 < /dev/null &
    pid="$!"
    printf '%s\n' "${pid}" > "${pid_file}"
    printf '{"regis":%s,"physical_gpu":%s,"pid":%s,"config":"%s","exp_dir":"%s"}\n' \
        "${regis}" "${gpu}" "${pid}" "${config}" "${exp_dir}" \
        > "${LOG_ROOT}/regis${regis}.json"
    echo "STARTED regis${regis}: GPU ${gpu}, pid ${pid}, log ${log}"
done
