_base_ = [
    "novel_adapter_ucgra_v2_k5_regis1.py"
]

__import__("pointcept.engines.novel_adapter_ucgra_v3_v3u_trainer")

train = dict(type="GFS_VL_NovelAdapterUCGRAV3_V3U_Trainer")

adapter_checkpoint = "/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp/exp/scannet200/ucgra_v3_rcssa_support_full_k5_regis1_20260809_run1/novel_class_adapter_ucgra_v3_last.pth"
adapter_v3_energy_quantiles = 257
adapter_v3_energy_points_per_record = 2048
adapter_v3_min_base_class_points = 64
adapter_v3_min_base_class_scenes = 8
adapter_v3_graph_weight = 0.25
adapter_v3_self_support_rho_max = 0.35
adapter_v3_self_support_min_seeds = 16
adapter_v3_self_support_max_seeds = 512
adapter_v3_base_pvalue_cap = 0.10
adapter_v3_target_margin = 0.02
adapter_v3_pair_weight = 1.0
adapter_v3_base_hinge_weight = 0.25

# The model owns all v3 risk decisions. These fusion-side checks stay
# non-restrictive while the original-VLM identity, model gate, bounded pair
# gap, and calibrated checkpoint threshold remain mandatory.
adapter_fusion_proposal_require_novel_top2 = False
adapter_fusion_proposal_edge_reliability = 0.0
adapter_fusion_proposal_edge_activity = 0.0
adapter_fusion_proposal_uncertainty = 0.0
adapter_fusion_proposal_score = 0.0
adapter_fusion_proposal_margin = -1.0
adapter_fusion_proposal_base_novel_gap = 10.0
adapter_fusion_proposal_novel_probability = 0.0
adapter_fusion_proposal_base_anchor_probability = 1.0

adapter_fusion_enable = True
adapter_fusion_side_view_enable = True
adapter_fusion_residual_enable = True
adapter_fusion_merge_enable = True
adapter_fusion_rescue_enable = False
adapter_fusion_proposal_enable = True
adapter_fusion_target_bridge_enable = True
adapter_fusion_target_pair_bridge_enable = True
adapter_fusion_target_capacity_projection_enable = True
adapter_fusion_target_capacity_projection_partial_weight = 0.10
adapter_fusion_target_capacity_projection_target_weight = 0.20
adapter_fusion_target_capacity_projection_proposal_weight = 0.20
adapter_fusion_target_bridge_require_adapted_top1 = True
adapter_fusion_candidate_reweight_enable = True
adapter_fusion_partial_weight_boost_enable = True
adapter_fusion_weight_overlap_mode = "top2"
adapter_fusion_target_bridge_candidate_weight = 0.20
adapter_fusion_proposal_candidate_weight = 0.20
adapter_fusion_added_partial_weight = 0.20

# ---- Trusted Propagation Gate (TPG) ----
# Default OFF: with these flags untouched, the v3 residual path is bit-for-bit
# identical to UCGRA v3.  Only the TPG audit config turns the gate on.
adapter_fusion_trusted_gate_enable = False
adapter_fusion_trusted_gate_agree = 0.75
adapter_fusion_trusted_gate_reliab = 0.00
adapter_fusion_trusted_gate_margin = 0.00
adapter_fusion_trusted_gate_base_pvalue = 0.10

# ---- AI Input Isolation (UCGRA v4 direction 1) ----
# Default OFF: with this flag untouched, the v3 residual path is bit-for-bit
# identical to UCGRA v3.  Only the AI-isolation audit config turns it on.
adapter_fusion_ai_isolation_enable = False

# ---- AI Post-Hoc Verification - Geometry (UCGRA v5 Part A) ----
# Default OFF.  When ON, the adapted AI runs with its (contaminated) anchors
# to preserve the v3 amplification, then only the points where the adapted AI
# differs from the original AI are re-checked against PTv3 GEOMETRY; deltas
# where PTv3 classifies the point as Base are reverted to the original AI
# label (an independent signal from the VLM features the AI trusts).
adapter_fusion_ai_geom_verify_enable = False
adapter_fusion_ai_geom_base_tau = 0.5
