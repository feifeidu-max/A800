#!/usr/bin/env bash
set -euo pipefail
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
REPO=/duqifei/duqifei/fewshot/GFS-3DSeg_GWs
LOG=$BASE/logs/gw_smoke_pretrain_H180_1epoch_rerun1.out
PIDFILE=$BASE/logs/gw_smoke_pretrain_rerun1.pid
cd "$REPO"
export CUDA_VISIBLE_DEVICES=4
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
nohup python3 pretrain/main.py \
  --phase pretrain --dataset scannet --cvfold 0 \
  --data_path /duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0 \
  --save_path $BASE/gw_smoke_pretrain_rerun1 \
  --pc_npts 2048 --pc_attribs xyzrgbXYZ --pc_augm \
  --edgeconv_widths '[[64,64], [64, 64], [64, 64]]' --dgcnn_k 20 --dgcnn_mlp_widths '[512, 256]' \
  --n_iters 1 --eval_interval 1 --batch_size 16 --n_workers 2 \
  --pretrain_lr 0.001 --pretrain_weight_decay 0.0001 --pretrain_step_size 50 --pretrain_gamma 0.5 \
  > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "pid=$(cat "$PIDFILE") log=$LOG"
