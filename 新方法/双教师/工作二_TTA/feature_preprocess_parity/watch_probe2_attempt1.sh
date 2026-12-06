#!/usr/bin/env bash
# Read-only supervision; SSH interruptions re-enter without launching experiments.
while true; do
    MSYS_NO_PATHCONV=1 ssh -o BatchMode=yes -o ConnectTimeout=15 a800 '/duqifei/duqifei/.conda/envs/pointcept/bin/python -I -B /duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108/supervision_v1/supervise.py watch --probe 2 --attempt 1'
    rc=$?
    if [ "$rc" -ne 255 ]; then
        exit "$rc"
    fi
    sleep 5
done
