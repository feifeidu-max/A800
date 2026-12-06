_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 B3-v2: the first risk policy over-pruned ScanNet200 by requiring
# both support margin and local consensus. This variant keeps PS=0.55 coverage,
# filters risky seeds only by local consensus, and raises AI confidence for
# risky classes instead of disabling AI expansion.
train = dict(type="GFS_VL_RiskPolicy_Trainer")
ps_thresh = 0.55
ai_consensus_enable = True
ai_consensus_voxel_size = 8
ai_consensus_min_count = 4
ai_consensus_min_ratio = 0.55
risk_policy_safe_class_sim = 0.60
risk_policy_point_sim_floor = 0.50
risk_policy_point_margin = 0.03
risk_policy_min_margin_keep_ratio = 0.65
risk_policy_local_voxel_size = 8
risk_policy_local_min_count = 4
risk_policy_local_min_ratio = 0.55
risk_policy_min_local_keep_ratio = 0.70
risk_policy_use_margin = False
risk_policy_use_local = True
risk_policy_risky_ai_mode = "raise"
risk_policy_risky_ai_delta = 0.03
risk_policy_max_logs = 40
