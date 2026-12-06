_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Upstream GFS-VL isolation probe: relaxed PS with stricter AI confidence.
ps_thresh = 0.55
ai_thresh = 0.95
