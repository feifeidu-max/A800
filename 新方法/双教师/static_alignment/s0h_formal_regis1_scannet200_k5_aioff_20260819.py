# S0-H FORMAL Phase-2 regis1: vanilla PS + HOP3D + AI-off (plan §7.4 / §9.2)
# Long-running cell. 80 epochs, single registration (regis1) to start;
# w_orth=0.1, HOP-Ent losses at official weights, bs2 single-GPU feasible.
_base_ = [
    "s0h_phase2_bs2_scannet200_k5_regis1_aioff_smoke_20260819.py"
]

enable_ai = False
ps_thresh = 0.6

epoch = 80
eval_epoch = 80
regis_train_list = ["regis1"]
nb_mix_blks = 3

enable_ogd = True
w_orth = 0.1
w_me = 0.2
me_mode = "kl"
w_ce = 0.1

batch_size = 2
num_worker = 8
enable_amp = True

backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"