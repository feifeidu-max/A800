_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_lpfa_lite.py"]

train = dict(type="GFS_VL_LPFA_SCBB_Trainer")
model = dict(enable_branch_logit_bias=True)
regis_train_list = ["regis1"]
lpfa_align_weight = 0.01
lpfa_max_points = 8192
lphr_branch_bias_shrink = 0.5
lphr_branch_bias_cap = 1.0
