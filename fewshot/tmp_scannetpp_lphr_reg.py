_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_lphr_protoinit.py"]

train = dict(type="GFS_VL_LPHR_Reg_Trainer")
regis_train_list = ["regis1"]
lphr_anchor_weight = 0.05
