_base_ = "f2_anchor_single_gpu_common.py"

save_path = "./exp/scannet200/dualteach_f2_anchor_isb_k5_regis3_single_gpu_20260821"
regis_train_list = ["regis3"]
data = dict(
    train=dict(
        dual_teacher_target_dir="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis3",
        dual_teacher_manifest="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis3/manifest.json",
    )
)
