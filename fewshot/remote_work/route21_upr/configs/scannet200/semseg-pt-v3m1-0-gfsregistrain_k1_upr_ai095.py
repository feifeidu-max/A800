_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# UPR-P1: keep pseudo-label selection unchanged, require stronger AI confidence.
ai_thresh = 0.95
