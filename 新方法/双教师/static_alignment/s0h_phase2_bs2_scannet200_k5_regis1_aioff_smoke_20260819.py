# S0-H 1-epoch smoke (bs2, single-GPU feasible): vanilla PS + HOP3D + AI-off.
# Interface validation only (plan §10-P2), not a metric run.
# bs2 matches the official single-GPU smoke precedent; bs8 needs ~38GB in
# orthogonal_decompose alone and OOMs on contended GPUs 0-2.
_base_ = [
    "codex_smoke_phase2_entropy_256_k5_regis1_bs2.py"
]

# --- S0-H specificity ---
enable_ai = False          # AI-off: keep PS-only targets, -1 elsewhere (plan §5.1)
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 1
eval_epoch = 1
regis_train_list = ["regis1"]
nb_mix_blks = 3

# reuse the formal Phase-1 checkpoint (plan §9.1)
backbone_weight = "./exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth"