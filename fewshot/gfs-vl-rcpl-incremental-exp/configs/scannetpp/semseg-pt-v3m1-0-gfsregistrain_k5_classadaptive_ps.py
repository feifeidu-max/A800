_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Upstream GFS-VL probe: keep the original PS threshold for all novel classes,
# and only relax reliable support-evidence classes to recover novel coverage.
train = dict(type="GFS_VL_ClassAdaptivePS_Trainer")
ps_class_base_thresh = 0.60
ps_class_relaxed_thresh = 0.55
ps_class_relax_ratio = 0.40
ps_class_min_support_points = 64
ps_class_max_support_points = 4096
ps_class_score_mode = "margin"
