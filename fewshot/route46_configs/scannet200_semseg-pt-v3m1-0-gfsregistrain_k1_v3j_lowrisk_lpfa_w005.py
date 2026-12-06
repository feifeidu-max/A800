_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1_rcpl_cqg_v3_base_singleton_guard.py"]

# Route46: ACIL-inspired weak analytic alignment for the 1-shot candidate pool.
# The support prototype is used only as a conservative training-time regularizer
# on labeled support points and low-risk singleton novel points. It does not
# replace the dense segmentation head.
train = dict(type="GFS_VL_RCPL_LowRisk_LPFA_Trainer")

regis_train_list = ["regis1"]
lpfa_align_weight = 0.005
lpfa_max_points = 8192
lowrisk_lpfa_singleton_only = True
