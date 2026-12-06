_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# UPR-P1: relaxed pseudo-label selection with adaptive infilling disabled.
ps_thresh = 0.55
ai_thresh = 1.10
