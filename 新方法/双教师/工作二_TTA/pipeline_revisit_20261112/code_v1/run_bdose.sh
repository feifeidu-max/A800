#!/bin/sh
# Candidate B dose scan across registrations.
set -u
ROOT=/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1
P=/duqifei/duqifei/.conda/envs/pointcept/bin/python
cd "${ROOT}/code_v1" || exit 2
export OMP_NUM_THREADS=4
for REG in "$@"; do
    OUT="${ROOT}/runs/bdose_reg${REG}_c24_a1"
    "${P}" -I -B b_dose.py --out "${OUT}" --registration "${REG}" \
        > "${OUT}.log" 2>&1
    echo "reg${REG} rc=$?" >> "${ROOT}/runs/bdose.rc"
done
