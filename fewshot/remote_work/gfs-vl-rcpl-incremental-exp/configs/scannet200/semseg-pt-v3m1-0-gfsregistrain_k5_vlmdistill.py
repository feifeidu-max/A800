_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

train = dict(type="GFS_VL_VLMDistill_Trainer")
model = dict(enable_vlm_feature_projection=True, vlm_feature_dim=512)
regis_train_list = ["regis1"]
vlm_distill_weight = 0.01
vlm_distill_target = "novel"
vlm_distill_max_points = 8192
