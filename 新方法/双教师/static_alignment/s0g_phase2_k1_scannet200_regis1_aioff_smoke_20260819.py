# S0-G 1-epoch smoke: vanilla PS + 原 GFS-VL 学生 + AI-off (plan §7.4 / §10-P2)
# Based on the official GFS-VL k1 smoke config; adds enable_ai=False (AI-off gate in
# gfs-vl-official GFS_VL_Trainer.target_calibrate, default True preserves the vanilla path).
_base_ = [
    "semseg-pt-v3m1-0-gfsregistrain_k1_smoke.py"
]

enable_ai = False          # AI-off: PS-only targets, unfilled stays -1
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 1
eval_epoch = 1
regis_train_list = ["regis1"]
batch_size = 1
num_worker = 0

data_root = "/duqifei/duqifei/fewshot/data/ScanNet200"
vlm_3d_weight = "/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth"
backbone_weight = "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"