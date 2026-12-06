_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# Route48: same support-balanced NB-Mix intervention as ScanNet200, applied
# over the current context-preserving foreground-tight geometry.
ai_thresh = 0.95

data = dict(
    train=dict(
        nb_mix_sampling="support_balanced",
        nb_mix_balance_power=0.5,
        nb_mix_max_weight_ratio=5.0,
        nb_mix_patch_mode="foreground_tight",
        nb_mix_fg_expand_ratio=1.375,
        nb_mix_max_bg_ratio=2.0,
    )
)
