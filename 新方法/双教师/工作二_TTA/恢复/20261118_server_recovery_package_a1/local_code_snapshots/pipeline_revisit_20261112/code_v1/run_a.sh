#!/bin/sh
# Candidate A across several registrations; one fresh output directory per reg.
set -u
ROOT=/chencen005/users/duqifei/work2_pipeline_revisit_20261112_v1
P=/duqifei/duqifei/.conda/envs/pointcept/bin/python
cd "${ROOT}/code_v1" || exit 2
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7
for REG in "$@"; do
    OUT="${ROOT}/runs/a_reg${REG}_c24_a1"
    nohup_log="${OUT}.log"
    "${P}" -I -B a_fragment.py --out "${OUT}" --registration "${REG}" \
        --s0-predictions "${ROOT}/runs/s_a13_r2to5_a1/predictions/reg${REG}_S0_sel.npz" \
        > "${nohup_log}" 2>&1
    echo "reg${REG} fit rc=$?" >> "${ROOT}/runs/a_r2to5.rc"
done
