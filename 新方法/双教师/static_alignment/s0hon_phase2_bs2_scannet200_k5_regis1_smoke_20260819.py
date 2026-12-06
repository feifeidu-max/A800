# S0-H-on 1-epoch smoke (bs2): vanilla GFS-VL infill (AI-on) + HOP3D Phase-2.
# Control arm per plan §5.1/§7.4/S0-H-on; uses the official AI-on path (enable_ai default True).
_base_ = [
    "codex_smoke_phase2_entropy_256_k5_regis1_bs2.py"
]

# AI-on: leave enable_ai unset (default True) -> official adaptive infilling path.
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 1
eval_epoch = 1
regis_train_list = ["regis1"]
nb_mix_blks = 3

backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"