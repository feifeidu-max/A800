_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# Route22 P2B: middle background cap after P2 showed bgcap1 helps ScanNet200 but hurts ScanNet++.
ai_thresh = 0.95

data = dict(
    train=dict(
        nb_mix_sampling="uniform",
        nb_mix_patch_mode="foreground_tight",
        nb_mix_fg_expand_ratio=1.25,
        nb_mix_max_bg_ratio=1.5,
    )
)
