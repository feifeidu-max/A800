# E6 regis2 same-source paired track (B-evidence upgrade v2).
# Everything inherited unchanged from the 20260821 screen: seed 41452776 via
# base chain, regis2 (seed20) support split, frozen RegionPLC regis2 evidence.
# ONLY the dual-teacher target package changes (f2_anchor_isb_regis2_v2).
_base_ = "f2_anchor_single_gpu_common.py"

save_path = "./exp/scannet200/dualteach_f2_anchor_isb_v2_k5_regis2_20260826"
regis_train_list = ["regis2"]
data = dict(
    train=dict(
        dual_teacher_target_dir="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis2_v2",
        dual_teacher_manifest="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis2_v2/manifest.json",
    )
)

# --- resume support: inject CheckpointLoader (must run AFTER BackboneLoader) ---
hooks = [
    dict(type="BackboneLoader", strict=False),
    dict(type="CheckpointLoader", strict=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver_MultiRegis", save_freq=None),
    dict(type="GFS_MultiregTrain_PreciseEvaluator", test_last=True),
]
