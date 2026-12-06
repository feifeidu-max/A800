_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# UPR-P1: stricter pseudo-label selection plus stronger AI confidence.
ps_thresh = 0.65
ai_thresh = 0.95
