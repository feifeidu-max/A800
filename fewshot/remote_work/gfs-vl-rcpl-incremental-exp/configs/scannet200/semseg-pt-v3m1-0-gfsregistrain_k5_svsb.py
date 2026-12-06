_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

train = dict(type="GFS_VL_SVSB_Trainer")
model = dict(enable_vlm_feature_projection=True, vlm_feature_dim=512)
regis_train_list = ["regis1"]
svsb_weight = 0.01
svsb_max_points = 4096
