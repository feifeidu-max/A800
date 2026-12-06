#!/usr/bin/env bash
set -u

ROOT="/duqifei/duqifei/fewshot"
TAG="${1:-route13_p0_lowquery_even_b12_seeds_20260529_31_20260528}"
LOG_DIR="${ROOT}/logs/offline_router_analysis/route13_p0_lowquery_even_b12_20260528"
DIAG_DIR="${ROOT}/logs/offline_router_analysis/label_free_router_diag_lowquery_even_b12"

echo "TAG=${TAG}"
echo "LOG_DIR=${LOG_DIR}"

echo "== route13 supervisor/processes =="
ps -eo pid,ppid,stat,args | grep -F "run_route13_p0_lowquery_seeds_gpu67_20260528.sh" | grep -v grep || true

echo "== active diagnostic processes =="
ps -eo pid,ppid,stat,args | grep -F "diagnose_router_label_free.py" | grep -v grep || true

echo "== pid files =="
find "${LOG_DIR}" -maxdepth 3 -type f -name "*.pid" -print -exec sh -c 'printf "  "; cat "$1"; printf "\n"' sh {} \; 2>/dev/null || true
find "${DIAG_DIR}" -maxdepth 2 -type f -path "*${TAG}*" -print 2>/dev/null || true
find "${DIAG_DIR}" -maxdepth 2 -type f -path "*seed20260529_20260528*" -name "*.pid" -print -exec sh -c 'printf "  "; cat "$1"; printf "\n"' sh {} \; 2>/dev/null || true
find "${DIAG_DIR}" -maxdepth 2 -type f -path "*seed20260530_20260528*" -name "*.pid" -print -exec sh -c 'printf "  "; cat "$1"; printf "\n"' sh {} \; 2>/dev/null || true
find "${DIAG_DIR}" -maxdepth 2 -type f -path "*seed20260531_20260528*" -name "*.pid" -print -exec sh -c 'printf "  "; cat "$1"; printf "\n"' sh {} \; 2>/dev/null || true

echo "== done markers =="
find "${LOG_DIR}" "${DIAG_DIR}" -maxdepth 2 -type f -name "done_*.status" -print -exec sh -c 'printf "  "; cat "$1"; printf "\n"' sh {} \; 2>/dev/null || true

echo "== oom scan =="
oom_hits="$(grep -R -i -E 'CUDA out of memory|torch\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory' \
  "${LOG_DIR}" \
  "${DIAG_DIR}"/*seed20260529_20260528* \
  "${DIAG_DIR}"/*seed20260530_20260528* \
  "${DIAG_DIR}"/*seed20260531_20260528* 2>/dev/null | head -20 || true)"
if [[ -n "${oom_hits}" ]]; then
  echo "${oom_hits}"
  echo "OOM_FOUND=1"
else
  echo "OOM_FOUND=0"
fi

echo "== gpu 6/7 =="
nvidia-smi -i 6,7 --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits

echo "== supervisor tail =="
tail -40 "${LOG_DIR}/supervisor_${TAG}.out" 2>/dev/null || true
