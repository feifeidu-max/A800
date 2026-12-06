# S0-G FORMAL regis1: vanilla PS + 原 GFS-VL 学生 + AI-off.
# Native GFS-VL schedule (20 ep) = different-budget reference vs HOP3D 80-ep cells
# (plan §9.2 note). AI-off via enable_ai=False gate in gfs-vl-official trainer.
_base_ = [
    "s0g_v2_phase2_k5_scannet200_regis1_aioff_smoke_20260819.py"
]

enable_ai = False
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 20
eval_epoch = 20
regis_train_list = ["regis1"]
batch_size = 2
num_worker = 8

data_root = "/duqifei/duqifei/fewshot/data/ScanNet200"
vlm_3d_weight = "/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth"
backbone_weight = "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"