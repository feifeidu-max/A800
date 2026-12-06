_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# Route21 P2A: disable adaptive infilling, then tighten NB-Mix geometry.
# This tests whether clean local novel support can recover coverage without
# amplifying 1-shot AI noise.
ai_thresh = 1.10

data = dict(
    train=dict(
        nb_mix_sampling="uniform",
        nb_mix_patch_mode="foreground_tight",
        nb_mix_fg_expand_ratio=1.5,
        nb_mix_max_bg_ratio=2.0,
    )
)
