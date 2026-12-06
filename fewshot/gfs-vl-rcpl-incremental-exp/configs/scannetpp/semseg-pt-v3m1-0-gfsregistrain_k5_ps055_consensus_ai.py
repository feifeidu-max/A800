_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Upstream GFS-VL probe: retain broader PS coverage, but prevent noisy
# point-wise Adaptive Infilling from spreading isolated novel seeds.
train = dict(type="GFS_VL_ConsensusAI_Trainer")
ps_thresh = 0.55
ai_consensus_enable = True
ai_consensus_voxel_size = 8
ai_consensus_min_count = 4
ai_consensus_min_ratio = 0.55
