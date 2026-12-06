_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1.py"]

# Route48: ACIL-inspired budget allocation through support-balanced NB-Mix.
# Keep UPR/AI and foreground-tight geometry, but allocate more mix budget to
# novel classes with tiny 1-shot foreground support.
ai_thresh = 0.95

data = dict(
    train=dict(
        nb_mix_sampling="support_balanced",
        nb_mix_balance_power=0.5,
        nb_mix_max_weight_ratio=5.0,
        nb_mix_patch_mode="foreground_tight",
        nb_mix_fg_expand_ratio=1.25,
        nb_mix_max_bg_ratio=2.0,
    )
)
