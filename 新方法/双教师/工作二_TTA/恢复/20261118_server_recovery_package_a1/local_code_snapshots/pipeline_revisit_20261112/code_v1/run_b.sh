#!/bin/sh
# Candidate B across several registrations; one fresh output directory per reg.
set -u
ROOT=/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1
P=/duqifei/duqifei/.conda/envs/pointcept/bin/python
cd "${ROOT}/code_v1" || exit 2
export OMP_NUM_THREADS=4
for REG in "$@"; do
    OUT="${ROOT}/runs/b_reg${REG}_c24_a1"
    "${P}" -I -B b_reconstruct.py --out "${OUT}" --registration "${REG}" \
        > "${OUT}.log" 2>&1
    echo "reg${REG} rc=$?" >> "${ROOT}/runs/b_r2to5.rc"
done
