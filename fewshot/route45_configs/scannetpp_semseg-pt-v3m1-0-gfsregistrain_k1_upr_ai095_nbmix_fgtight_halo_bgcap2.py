_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k1_upr_ai095_nbmix_fgtight.py"]

# Route45: 1-shot bright-sentinel probe.
# Same rule as ScanNet200, with no dataset-specific thresholds. This tests
# whether halo retention can preserve the strong ScanNet++ regis1 behavior.
data = dict(
    train=dict(
        nb_mix_placement="edge",
        nb_mix_fg_expand_ratio=2.0,
        nb_mix_max_bg_ratio=2.0,
    )
)
