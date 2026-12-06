_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Upstream GFS-VL isolation probe: relaxed PS without Adaptive Infilling.
ps_thresh = 0.55
ai_thresh = 1.10
