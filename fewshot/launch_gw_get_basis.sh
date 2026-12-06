#!/usr/bin/env bash
set -euo pipefail
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
REPO=/duqifei/duqifei/fewshot/GFS-3DSeg_GWs
LOG=$BASE/logs/gw_smoke_get_basis_H180.out
PIDFILE=$BASE/logs/gw_smoke_get_basis_H180.pid
cd "$REPO"
export CUDA_VISIBLE_DEVICES=4
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
nohup python3 get_basis.py \
  --save_path $BASE/gw_smoke_H180_basis \
  --pretrain_checkpoint_path $BASE/gw_smoke_pretrain_rerun1log_pretrain_scannet_S0_LongTail \
  --cvfold 0 \
  --data_path /duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0 \
  --num_cnt 180 --dataset scannet \
  --batch_size 16 --n_workers 2 --pc_npts 2048 --pc_attribs xyzrgbXYZ \
  > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "pid=$(cat "$PIDFILE") log=$LOG"
