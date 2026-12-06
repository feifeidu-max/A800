_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 B4: preserve PS055 + consensus-AI coverage, but reduce the CE
# contribution of low-local-consensus pseudo labels instead of deleting them.
train = dict(type="GFS_VL_SoftWeight_Trainer")
ps_thresh = 0.55
ai_consensus_enable = True
ai_consensus_voxel_size = 8
ai_consensus_min_count = 4
ai_consensus_min_ratio = 0.55
soft_weight_voxel_size = 8
soft_weight_local_floor = 0.55
soft_weight_local_scale = 0.45
soft_weight_ps_low = 0.50
soft_weight_ai = 0.70
soft_weight_min = 0.35
