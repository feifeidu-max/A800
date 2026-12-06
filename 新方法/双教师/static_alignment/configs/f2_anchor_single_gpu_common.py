"""Common F2 configuration: one GPU / one registration with batch parity.

The formal HOP3D result remains the canonical baseline.  This config is a
three-registration screen only: local micro-batch 2 with accumulation 4 gives
the same effective global batch (8) and the same 150 optimizer updates/epoch as
the original four-GPU protocol.
"""

_base_ = "../../exp/scannet200/hop3d_formal_phase2_scannet200_k5_regis1_worth0p1_bs8fallback_20260702_run1/config.py"

custom_imports = dict(
    imports=["dual_teacher_v4.hop3d_extensions"],
    allow_failed_imports=False,
)

# Formal run: 4 GPUs × local batch 2 = effective batch 8.
# Screen run: 1 GPU × local batch 2 × accumulate 4 = effective batch 8.
num_worker = 3
batch_size = 2
dual_teacher_accum_steps = 4
dual_teacher_expected_micro_batch = 2
train = dict(type="GFS_VL_DualTeacherAccum_Trainer")

# Child configs set the r-specific target package and registration split.
data = dict(
    train=dict(
        type="ScanNet200Dataset_DualTeacherAnchorTrain",
        dual_teacher_target_dir="__SET_BY_CHILD__",
        dual_teacher_manifest="__SET_BY_CHILD__",
        dual_teacher_strict=True,
        dual_teacher_anchor_cache_size=8,
    )
)
