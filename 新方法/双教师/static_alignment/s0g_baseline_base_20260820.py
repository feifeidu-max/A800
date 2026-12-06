# S0-G 基线（勘误后 · 2026-08-20）：原生 GFS-VL AI 恒开 + vanilla PS + 原 GFS-VL 学生，
# Open3DIS 不参与。继承官方 vanilla k5（原生 AI=True）；单卡 bs=2。
_base_ = [
    "semseg-pt-v3m1-0-gfsregistrain_k5.py"
]

epoch = 20
eval_epoch = 20
batch_size = 2
num_worker = 8

# 原生 AI 恒开：不设置 enable_ai（默认 True）
ps_thresh = 0.6
ai_thresh = 0.9
nb_mix_blks = 3

data_root = "/duqifei/duqifei/fewshot/data/ScanNet200"
vlm_3d_weight = "/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth"
backbone_weight = "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"