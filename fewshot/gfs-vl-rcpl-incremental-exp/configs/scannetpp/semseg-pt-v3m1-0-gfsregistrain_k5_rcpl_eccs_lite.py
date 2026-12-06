_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3x_static_partial_adaptive_retain.py"]

epoch = 20
eval_epoch = 20

# ECCS-lite impl0:
# 1) keep RCCS/v3J base-conflict singleton guard through the v3X base config;
# 2) use per-class support quantiles through the hybrid RCPL threshold;
# 3) use continuous candidate weights in the partial-label loss;
# 4) preserve the base classifier by a light head-anchor regularizer.
rcpl_threshold_mode = "hybrid"
rcpl_alpha = 0.2
rcpl_eta = 0.7
rcpl_quantile_margin = 0.1
rcpl_q_min = 0.1
rcpl_q_max = 0.7

rcpl_weighted_pl = True
rcpl_weight_temp = 0.2

rcpl_beta_anchor = 0.01
rcpl_beta_rep = 0.0
rcpl_bar_topk_base = 3
rcpl_bar_margin = 0.2

# ScanNet++ is more sensitive to base-collapse, so keep the retain path soft.
rcpl_v3u_soft_retain_partial_weight = 0.20
rcpl_v3next_static_partial_adaptive_retain = True
