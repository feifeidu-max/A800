_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_lphr_reg.py"]

train = dict(type="GFS_VL_LPHR_Reg_Trainer")
regis_train_list = ["regis1"]
lphr_anchor_weight = 0.05
lphr_reliability_anchor = True
lphr_reliability_count_thr = 2000.0
lphr_reliability_margin_scale = 2.0
lphr_reliability_min_weight = 0.1
