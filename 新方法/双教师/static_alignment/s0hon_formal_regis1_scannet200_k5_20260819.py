# S0-H-on FORMAL Phase-2 regis1: vanilla GFS-VL infill (AI-on) + HOP3D.
# Control arm; same HOP3D Phase-2 budget as S0-H (80 ep), w_orth=0.1, bs2 single-GPU.
_base_ = [
    "s0hon_phase2_bs2_scannet200_k5_regis1_smoke_20260819.py"
]

# AI-on: enable_ai unset -> default True (official adaptive infilling).
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 80
eval_epoch = 80
regis_train_list = ["regis1"]
nb_mix_blks = 3
batch_size = 2
num_worker = 8
enable_amp = True

backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"