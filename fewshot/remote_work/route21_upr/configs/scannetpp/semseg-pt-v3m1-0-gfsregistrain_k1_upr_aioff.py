_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# UPR-P1: isolate pseudo-label selection by disabling adaptive infilling.
ai_thresh = 1.10
