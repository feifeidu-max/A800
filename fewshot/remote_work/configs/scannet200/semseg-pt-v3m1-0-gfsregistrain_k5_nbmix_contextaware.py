_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5.py"]

# Route10 C2: isolate placement quality by keeping original NB-Mix class
# sampling uniform and only moving inserted novel patches to plausible contexts.
data = dict(
    train=dict(
        nb_mix_sampling="uniform",
        nb_mix_placement="context_aware",
        nb_mix_context_jitter=0.25,
    )
)
