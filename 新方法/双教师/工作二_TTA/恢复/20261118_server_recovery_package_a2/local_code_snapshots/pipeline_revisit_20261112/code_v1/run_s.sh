#!/bin/sh
# Fit then score one S-experiment run; writes <OUT>.rc with the final exit code.
set -u
OUT="$1"
GRID="$2"
REGS="$3"
ARMS="$4"
shift 4
cd /chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1/code_v1 || exit 2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
: > "${OUT}.log"
python3 -I -B s_bank64.py --out "${OUT}" --grid "${GRID}" --registrations "${REGS}" \
    --arms "${ARMS}" "$@" >> "${OUT}.log" 2>&1
rc=$?
if [ "${rc}" -eq 0 ]; then
    python3 -I -B s_bank64.py --out "${OUT}" --stage score >> "${OUT}.log" 2>&1
    rc=$?
fi
echo "${rc}" > "${OUT}.rc"
