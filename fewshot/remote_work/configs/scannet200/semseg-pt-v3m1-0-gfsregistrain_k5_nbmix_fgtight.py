_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 C0 diagnosis showed that original NB-Mix inserts many patch points
# while only a small fraction carries novel foreground supervision. This keeps
# the training recipe unchanged and tightens only the inserted patch geometry.
data = dict(
    train=dict(
        nb_mix_sampling="hardclass",
        nb_mix_hardclass_weight_file="data/nbmix_hardclass/scannet200_recoverable_hardclass_weights.json",
        nb_mix_patch_mode="foreground_tight",
        nb_mix_fg_expand_ratio=1.5,
        nb_mix_max_bg_ratio=2.0,
    )
)
