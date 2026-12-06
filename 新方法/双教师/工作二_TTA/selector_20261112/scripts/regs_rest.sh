#!/bin/bash
# Sequential driver: dump C24 for reg3..reg5, then run the source+logit readout for each.
set -u
N=/chencen005/users/duqifei/work2_selector_20261112_v1
P=/duqifei/duqifei/.conda/envs/pointcept/bin/python
U=/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109/runs
L=/chencen005/users/duqifei/work2_decision_repair_20261111_v2/plans_v3/dev_scene_lists.json
for reg in 3 4 5; do
  D=$N/dumps/scpp_k5_r${reg}_c24_s20261106
  echo "### dump reg${reg}"
  env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 \
    $P -I -B $N/scripts/dump_feat.py scpp_k5_r${reg} c24 20261106 "$D"
  if [ ! -f "$D/summary.json" ]; then echo "### dump reg${reg} incomplete"; exit 1; fi
  [ -e "$D/dump" ] || ln -s . "$D/dump"
  echo "### readout reg${reg}"
  env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" \
    $P -I -B $N/scripts/source_feature_ridge.py scpp_k5_r${reg} \
    $U/scpp_k5_r${reg}_support_s20261106_a1 "$D" $L $N/analysis/sf_reg${reg}_c24.json c24
done
echo "### ALL_DONE"
