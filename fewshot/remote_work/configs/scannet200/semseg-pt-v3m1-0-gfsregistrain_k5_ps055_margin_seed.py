_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 B2: keep relaxed PS class coverage, but filter PS-kept novel seed
# points by point-level support-prototype confidence and margin.
train = dict(type="GFS_VL_MarginSeed_Trainer")
ps_thresh = 0.55
ps_seed_point_sim_floor = 0.50
ps_seed_point_margin = 0.03
