_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight.py"]

# Route45: 1-shot low-tail probe.
# Keep the high-confidence AI and foreground-tight NB-Mix family, but retain a
# modest local halo so thin/context-dependent novel support patches survive
# voxelization/cropping without overwhelming base supervision.
data = dict(
    train=dict(
        nb_mix_placement="edge",
        nb_mix_fg_expand_ratio=2.0,
        nb_mix_max_bg_ratio=2.0,
    )
)
