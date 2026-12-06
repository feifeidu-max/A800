_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_lpfa_lite.py"]

train = dict(type="GFS_VL_LPFA_NCM_Trainer")
regis_train_list = ["regis1"]
lpfa_align_weight = 0.01
lpfa_ncm_weight = 0.01
lpfa_ncm_margin = 0.1
lpfa_max_points = 8192
lpfa_ncm_max_points = 8192
