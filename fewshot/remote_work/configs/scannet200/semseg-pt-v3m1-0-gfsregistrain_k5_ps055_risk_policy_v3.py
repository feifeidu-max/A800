_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 B3-v3: v1/v2 showed that support-margin based risk triggering
# over-prunes ScanNet200. This variant removes margin from the risk trigger:
# only low local consensus or near-threshold class similarity can make a class
# risky. Risky seeds are filtered by local consensus; risky AI uses a stricter
# threshold instead of being disabled.
train = dict(type="GFS_VL_RiskPolicy_Trainer")
ps_thresh = 0.55
ai_consensus_enable = True
ai_consensus_voxel_size = 8
ai_consensus_min_count = 4
ai_consensus_min_ratio = 0.55
risk_policy_safe_class_sim = 0.60
risk_policy_point_sim_floor = 0.50
risk_policy_point_margin = 0.03
risk_policy_min_margin_keep_ratio = -1.0
risk_policy_local_voxel_size = 8
risk_policy_local_min_count = 4
risk_policy_local_min_ratio = 0.55
risk_policy_min_local_keep_ratio = 0.70
risk_policy_use_margin = False
risk_policy_use_local = True
risk_policy_risky_ai_mode = "raise"
risk_policy_risky_ai_delta = 0.03
risk_policy_max_logs = 40
