# S0-H 基线（勘误后 · 2026-08-20）：原生 GFS-VL AI 恒开 + vanilla PS + HOP3D，
# Open3DIS 不参与（不改 PS 也不改 AI）。继承 s0hon_formal（原生 AI=True, 80ep, bs1+65536）配置语义。
_base_ = [
    "s0hon_formal_regis1_scannet200_k5_20260819.py"
]

epoch = 80
eval_epoch = 80
batch_size = 1
num_worker = 8
enable_amp = True

# 原生 AI 恒开：不设置 enable_ai（默认 True），保留 GFS-VL adaptive infill
ps_thresh = 0.6
ai_thresh = 0.9
nb_mix_blks = 3
enable_ogd = True
w_orth = 0.1
w_me = 0.2
me_mode = "kl"
w_ce = 0.1

backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"