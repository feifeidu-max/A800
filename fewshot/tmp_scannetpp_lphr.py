_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

train = dict(type="GFS_VL_LPHR_Trainer")
regis_train_list = ["regis1"]

