_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 C1 refinement: keep original GFS-VL training unchanged and make
# NB-Mix hard-class sampling reliability-gated rather than aggressively low-IoU driven.
data = dict(
    train=dict(
        nb_mix_sampling="hardclass",
        nb_mix_hardclass_weight_file="data/nbmix_hardclass/scannet200_recoverable_hardclass_weights.json",
    )
)
