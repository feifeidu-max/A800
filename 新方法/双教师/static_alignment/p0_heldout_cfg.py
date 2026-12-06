_base_ = [
    "novel_adapter_ucgra_v3_heldout_val_audit_20260809.py"
]

__import__("pointcept.engines.novel_adapter_v3u_geopurify_p0_trainer")

train = dict(type="GFS_VL_GeoPurifyP0_Trainer")

# P0 pre-registered diagnosis: capture the adapter's spatial-KNN neighbor graph
# per point so the class-agnostic raw-PTv3 geometric affinity evidence can be
# computed.  No other behaviour changes; the full frozen v3 audit still runs.
adapter_fusion_p0_store_neighbor = True

# Baseline v3 pipeline (matches the v3 doc noise numbers: exact precision
# 51.5%, noise 48.5%).  Hard participation / post-hoc gates stay OFF so the
# channel association reflects the baseline candidate/partial/hard routing
# that PAP-C is meant to guard.
adapter_fusion_hard_participation_enable = False
adapter_fusion_ai_anchor_geometry_select = False
adapter_fusion_ai_isolation_enable = False
adapter_fusion_ai_geom_verify_enable = False
adapter_fusion_trusted_gate_enable = False
