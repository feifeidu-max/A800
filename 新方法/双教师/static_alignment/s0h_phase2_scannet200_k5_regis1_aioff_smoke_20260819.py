# S0-H 1-epoch smoke: vanilla PS + HOP3D (Phase-2) + AI-off (plan §5.1/§7.4/P2)
# Based on the official Phase-2 bs8fallback config (w_orth=0.1, Phase-1 ckpt).
# enable_ai=False -> AI-off branch: PS-only targets, unfilled remains -1.
_base_ = [
    "codex_formal_repair_phase2_scannet200_k5_regis1_worth0p1_bs8fallback_20260702.py"
]

# interface / AI-off gate
enable_ai = False
ps_thresh = 0.6
ai_thresh = 0.9

# smoke: single epoch, single registration
epoch = 1
eval_epoch = 1
regis_train_list = ["regis1"]
nb_mix_blks = 3
enable_amp = True
batch_size = 8
num_worker = 8

# HOP-OGD / entropy settings stay official (w_orth=0.1)
enable_ogd = True
w_orth = 0.1
w_me = 0.2
me_mode = "kl"
w_ce = 0.1

backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"