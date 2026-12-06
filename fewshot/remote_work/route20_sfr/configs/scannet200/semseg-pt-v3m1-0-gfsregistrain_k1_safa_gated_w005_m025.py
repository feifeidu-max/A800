_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1_lphr_protoinit.py"]

train = dict(type="GFS_VL_LPFA_Gated_Trainer")
regis_train_list = ["regis1"]
lpfa_align_weight = 0.005
lpfa_max_points = 8192
lpfa_gate_margin = 0.25
lpfa_gate_require_target_top = False
