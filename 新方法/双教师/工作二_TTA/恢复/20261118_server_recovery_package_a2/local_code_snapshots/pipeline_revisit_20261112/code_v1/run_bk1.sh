#!/bin/sh
# Candidate B on the ScanNet++ 1-shot setting, two registrations at a time.
set -u
ROOT=/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1
P=/duqifei/duqifei/.conda/envs/pointcept/bin/python
cd "${ROOT}/code_v1" || exit 2
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7
: > "${ROOT}/runs/bk1.rc"
for BATCH in "1 2" "3 4" "5"; do
    for REG in ${BATCH}; do
        "${P}" -I -B b_fullval.py --out "${ROOT}/runs/bfull_k1_reg${REG}_a1" \
            --registration "${REG}" --shot 1 \
            > "${ROOT}/runs/bfull_k1_reg${REG}_a1.log" 2>&1 &
    done
    wait
    for REG in ${BATCH}; do
        if [ -f "${ROOT}/runs/bfull_k1_reg${REG}_a1/report.json" ]; then
            echo "reg${REG} ok" >> "${ROOT}/runs/bk1.rc"
        else
            echo "reg${REG} failed" >> "${ROOT}/runs/bk1.rc"
        fi
    done
done
