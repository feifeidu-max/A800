#!/usr/bin/env bash
set -u

ROOT="/duqifei/duqifei/fewshot"
TAG="${1:-route13_p1b_dynamic_budget_cw_lowtail_dBAB_20260528}"
LOG_DIR="${ROOT}/logs/route13_p1b_dynamic_budget_cw_lowtail"
PID_DIR="${LOG_DIR}/pids_${TAG}"
RUNNER="${ROOT}/scripts/run_route13_p1b_dynamic_budget_cw_lowtail_gpu67_20260528.sh"

mkdir -p "${PID_DIR}"
chmod +x "${RUNNER}"
cd "${ROOT}" || exit 1

nohup bash "${RUNNER}" "${TAG}" > "${LOG_DIR}/nohup_${TAG}.out" 2>&1 &
pid=$!
echo "${pid}" > "${PID_DIR}/supervisor.pid"
echo "${pid}"
