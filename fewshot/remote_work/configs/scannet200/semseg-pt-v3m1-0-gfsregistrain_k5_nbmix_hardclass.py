_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 C1: keep the original GFS-VL training recipe unchanged and only
# reweight novel-base mix class sampling by diagnosis-derived hard classes.
data = dict(
    train=dict(
        nb_mix_sampling="hardclass",
        nb_mix_hardclass_weight_file="data/nbmix_hardclass/scannet200_hardclass_weights.json",
    )
)
