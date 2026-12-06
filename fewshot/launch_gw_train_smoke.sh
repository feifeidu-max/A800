#!/usr/bin/env bash
set -euo pipefail
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
REPO=/duqifei/duqifei/fewshot/GFS-3DSeg_GWs
SAVE=$BASE/gw_smoke_train_H180_k5_5epoch
LOG=$BASE/logs/gw_smoke_train_H180_k5_5epoch.out
PIDFILE=$BASE/logs/gw_smoke_train_H180_k5_5epoch.pid
mkdir -p "$SAVE"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=4
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
nohup python3 train.py \
  --save_path "$SAVE" \
  --pc_augm --dataset scannet --k_shot 5 --phase train --cvfold 0 \
  --basis_path $BASE/gw_smoke_H180_basis/GlobalKmeans_EdgeConv123_cnt=180_energy=095_SVDReconstruct.pkl \
  --data_path /duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0 \
  --testing_data_path /duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0_test \
  --use_pretrain_weight --pretrain_checkpoint_path $BASE/gw_smoke_pretrain_rerun1log_pretrain_scannet_S0_LongTail \
  --epochs 5 --energy 0.95 --total_classes 21 --eval_weight 1. \
  --batch_size 16 --n_workers 2 \
  > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "pid=$(cat "$PIDFILE") log=$LOG save=$SAVE"
