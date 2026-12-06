_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain.py"]

# v3AO diagnostic variant:
# keep the v3U evidence-aware soft-retain trigger unchanged, but reduce the
# retained partial-label weight from 0.35 to 0.20. This isolates whether the
# v3AN split-level failures come from excessive retained-supervision strength
# rather than from the trigger itself.
rcpl_v3u_soft_retain_partial_weight = 0.20
