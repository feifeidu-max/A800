#!/usr/bin/env bash
set -euo pipefail
BASE=/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627
REPO=/duqifei/duqifei/fewshot/GFS-3DSeg_GWs
PRETRAIN=$BASE/gw_smoke_pretrain_rerun1log_pretrain_scannet_S0_LongTail
DATA=/duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0
TEST=/duqifei/duqifei/fewshot/data/GW_compatible_ScanNet20_smoke/blocks_bs1.0_s1.0_test
mkdir -p "$BASE/logs" "$BASE/configs_snapshot"
cat > "$BASE/candidate_manifest_gw_migration_full.json" <<'JSON'
{
  "benchmark_status": "GW-compatible ScanNet20 migration benchmark; not native ScanNet200/ScanNet++",
  "repo": "/duqifei/duqifei/fewshot/GFS-3DSeg_GWs",
  "official_commit": "b14316d27bd708c6625d51c197d53466ede807c7",
  "candidate_H": [100, 150, 180, 250, 400],
  "official_default_H": 180,
  "shared_pretrain_checkpoint": "/duqifei/duqifei/fewshot/results/gw_libra_compare_20260627/gw_smoke_pretrain_rerun1log_pretrain_scannet_S0_LongTail/checkpoint.tar",
  "train_epochs_for_migration_probe": 5,
  "batch_size": 16,
  "dataset": "GW_compatible_ScanNet20_smoke",
  "frozen_before_running": true
}
JSON
run_one() {
  local H=$1
  local GPU=$2
  local TAG=gw_migration_H${H}_k5_5epoch
  local BASIS_DIR=$BASE/${TAG}_basis
  local SAVE_DIR=$BASE/${TAG}_train
  local LOG=$BASE/logs/${TAG}.out
  local PIDFILE=$BASE/logs/${TAG}.pid
  local STATUS=$BASE/logs/${TAG}.status
  mkdir -p "$BASIS_DIR" "$SAVE_DIR"
  (
    set +e
    cd "$REPO"
    export CUDA_VISIBLE_DEVICES=$GPU
    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
    START_TS=$(date +%s)
    echo "START tag=$TAG H=$H gpu=$GPU start_ts=$START_TS" > "$STATUS"
    echo "===== GET_BASIS H=$H GPU=$GPU ====="
    python3 get_basis.py \
      --save_path "$BASIS_DIR" \
      --pretrain_checkpoint_path "$PRETRAIN" \
      --cvfold 0 --data_path "$DATA" --num_cnt "$H" --dataset scannet \
      --batch_size 16 --n_workers 2 --pc_npts 2048 --pc_attribs xyzrgbXYZ
    RC1=$?
    echo "GET_BASIS_EXIT=$RC1"
    if [ "$RC1" -ne 0 ]; then echo "exit_code=$RC1 stage=get_basis" >> "$STATUS"; exit "$RC1"; fi
    BASIS=$(find "$BASIS_DIR" -name "GlobalKmeans_EdgeConv123_cnt=${H}_energy=095_SVDReconstruct.pkl" | head -1)
    echo "BASIS=$BASIS"
    echo "===== TRAIN H=$H GPU=$GPU ====="
    python3 train.py \
      --save_path "$SAVE_DIR" \
      --pc_augm --dataset scannet --k_shot 5 --phase train --cvfold 0 \
      --basis_path "$BASIS" \
      --data_path "$DATA" --testing_data_path "$TEST" \
      --use_pretrain_weight --pretrain_checkpoint_path "$PRETRAIN" \
      --epochs 5 --energy 0.95 --total_classes 21 --eval_weight 1. \
      --batch_size 16 --n_workers 2
    RC2=$?
    END_TS=$(date +%s)
    echo "TRAIN_EXIT=$RC2"
    echo "exit_code=$RC2 stage=train end_ts=$END_TS elapsed_sec=$((END_TS-START_TS))" >> "$STATUS"
    exit "$RC2"
  ) > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  echo "$TAG,$H,$GPU,$(cat "$PIDFILE"),$LOG,$STATUS"
}
run_one 100 4
run_one 150 5
run_one 250 6
run_one 400 7
