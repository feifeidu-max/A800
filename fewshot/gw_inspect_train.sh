#!/usr/bin/env bash
set -u
cd /duqifei/duqifei/fewshot/GFS-3DSeg_GWs
echo SAVE_LINES
grep -nE 'torch\.save|train_epoch|max_hm|Model Saved|start_val_epoch|save_freq|evaluate' train.py util/checkpoint_util.py | head -160 || true
echo TRAIN_LOOP
sed -n '500,590p' train.py
echo NP_ALIAS
grep -RInE 'np\.(int|float|bool)' train.py dataloaders model runs util get_basis.py pretrain | head -200 || true
