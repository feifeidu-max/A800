# RCPL Experiment Notes

## Prepared Layout

- Code: `/mnt/sda1/feifei/FewShot/gfs-vl-official`
- Processed ScanNet200: `data/ScanNet200`
- Expected processed ScanNet++: `data/ScanNetpp`
- Expected 3D VLM weight: `pretrain_weights/sparseunet32_636.pth`
- Expected ScanNet200 backbone: `pretrain_weights/backbone_weights/scannet200/model_best.pth`
- Expected ScanNet++ backbone: `pretrain_weights/backbone_weights/scannetpp/model_best.pth`

`data` and `pretrain_weights` in this repo are symlinks to the shared
directories under `/mnt/sda1/feifei/FewShot`.

## Download Commands

```bash
cd /mnt/sda1/feifei/FewShot
wget -4 -c -O pretrain_weights/sparseunet32_636.pth \
  https://hf-mirror.com/ZhaochongAn/GFS_VL/resolve/main/3d_vlm_weight/sparseunet32_636.pth
wget -4 -c -O pretrain_weights/backbone_weights/scannet200/model_best.pth \
  https://hf-mirror.com/ZhaochongAn/GFS_VL/resolve/main/backbone_weights/scannet200/model_best.pth
wget -4 -c -O pretrain_weights/backbone_weights/scannetpp/model_best.pth \
  https://hf-mirror.com/ZhaochongAn/GFS_VL/resolve/main/backbone_weights/scannetpp/model_best.pth
wget -4 -c -O downloads/ScanNetpp.tar.gz \
  https://hf-mirror.com/datasets/ZhaochongAn/GFS_PCS_Datasets/resolve/main/ScanNetpp.tar.gz
tar -xzf downloads/ScanNetpp.tar.gz -C data
```

## Main Commands

Baseline, ScanNet200 5-shot regis1 only:

```bash
cd /mnt/sda1/feifei/FewShot/gfs-vl-official
sh scripts/train.sh -p python -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5 \
  -n b0_gfsvl_k5_regis1 -g 1 \
  -o batch_size=2 -o num_worker=8 \
  -o regis_train_list='["regis1"]' \
  -o vlm_3d_weight=./pretrain_weights/sparseunet32_636.pth \
  -o backbone_weight=./pretrain_weights/backbone_weights/scannet200/model_best.pth
```

RCPL staged ablations, ScanNet200 5-shot regis1:

```bash
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p1_fixed_regis1 -n p1_fixed_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p2_support_regis1 -n p2_support_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p3_neg_regis1 -n p3_neg_k5_regis1 -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 -n p4_hybrid_k5_regis1 -g 1
```

Formal ScanNet200 runs:

```bash
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl -n rcpl_k5_full -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_bar -n rcpl_bar_k5_full -g 1
sh scripts/train.sh -p python -d scannet200 -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl -n rcpl_k1_full -g 1
```

ScanNet++ confirmation:

```bash
sh scripts/train.sh -p python -d scannetpp -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl -n rcpl_scpp_k1_full -g 1
```

## Logged RCPL Signals

The trainer writes the following values through the existing information hook:

- `loss_hard`
- `loss_partial`
- `loss_bar`
- `rcpl_candidate_size`
- `rcpl_singleton_ratio`
- `rcpl_partial_ratio`
- `rcpl_ignore_ratio`
