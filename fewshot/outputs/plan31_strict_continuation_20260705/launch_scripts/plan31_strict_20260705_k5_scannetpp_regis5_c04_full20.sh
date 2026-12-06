#!/usr/bin/env bash
set -e
cd /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp
CUDA_VISIBLE_DEVICES=4 python scripts/auto_resume_train.py \
  --dataset scannetpp \
  --config semseg-pt-v3m1-0-gfsregistrain_k5_nbmix_support_balanced \
  --exp-name plan31_strict_20260705_k5_scannetpp_regis5_c04_full20_rerun1 \
  --gpu 4 \
  --num-gpus 1 \
  --python /duqifei/duqifei/.conda/envs/pointcept/bin/python \
  --bs-list 12 \
  --resume-from /duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannetpp/active_5ep20ep_short5_20260614_k5_scannetpp_regis5_c04_attempt01_bs12_chunk32768/model/regis5_model_last.pth \
  --regis regis5 \
  --option 'regis_train_list=[regis5]' \
  --option backbone_weight=/duqifei/duqifei/fewshot/exp/scannetpp/ptv3_bk/model/model_best.pth \
  --option epoch=20 \
  --option eval_epoch=20 \
  --option batch_size=12 \
  --option batch_size_val=1 \
  --option batch_size_test=1 \
  --option num_worker=0 \
  --option seed=59520000 \
  --poll-seconds 30 \
  --max-attempts 1 \
  --no-auto-speedup-on-idle \
  --no-epoch-rebatch \
  --rcpl-chunk-list 32768
