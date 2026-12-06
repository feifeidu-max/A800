# Dual-teacher P1 v2: self-validating keyed RegionPLC evidence dump on val (312 scenes).
# Same frozen audit machinery as v1; adds origin_segment_raw / origin_coord / coord_dumped
# anchors and a per-scene GT/coord alignment self-check.
_base_ = [
    "novel_adapter_ucgra_v3_geopurify_p0_heldout_20260812.py"
]

__import__("pointcept.engines.novel_adapter_v3u_geopurify_p1_keyed_v2_trainer")

train = dict(type="GFS_VL_GeoPurifyP1KeyedV2_Trainer")

# ---- P1 keyed dump knobs ----
p1_select_all = True
p1_dump_dir = "/chencen005/users/duqifei/regionplc_val_evidence/v2"

# ---- frozen / baseline flags (inherit the heldout baseline routing) ----
adapter_fusion_hard_participation_enable = False
adapter_fusion_ai_isolation_enable = False
adapter_fusion_ai_geom_verify_enable = False
adapter_fusion_trusted_gate_enable = False
adapter_fusion_p0_store_neighbor = True