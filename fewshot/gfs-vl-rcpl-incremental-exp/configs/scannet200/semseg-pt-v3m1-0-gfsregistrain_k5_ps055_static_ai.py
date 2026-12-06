_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Upstream GFS-VL probe: keep relaxed PS coverage, but prevent PS-noisy
# scene-level prototypes from driving Adaptive Infilling.
train = dict(type="GFS_VL_StaticAI_Trainer")
ps_thresh = 0.55
