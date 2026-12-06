_base_ = "f2_anchor_single_gpu_common.py"

save_path = "./exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis2_20260828"
regis_train_list = ["regis2"]

# V3 stack: A1 + A2
anchor_w_alpha = 3.0
anchor_w_tau = 0.6
noise_class_ids = [12, 14, 15, 16, 17, 21, 23, 25, 26, 27, 29, 33, 34, 36, 37, 39, 46, 50, 53, 54, 55, 56]
noise_weight = 0.4
class_weight = {
    "0": 1.000000,
    "1": 1.000000,
    "2": 1.000000,
    "3": 1.000000,
    "4": 1.000000,
    "5": 1.000000,
    "6": 1.000000,
    "7": 1.000000,
    "8": 1.000000,
    "9": 1.000000,
    "10": 1.000000,
    "11": 1.000000,
    "12": 0.500000,
    "13": 1.721749,
    "14": 1.641922,
    "15": 1.721749,
    "16": 0.500000,
    "17": 0.500000,
    "18": 0.762747,
    "19": 0.611234,
    "20": 0.500000,
    "21": 1.018769,
    "22": 0.644936,
    "23": 0.500000,
    "24": 1.721749,
    "25": 0.500000,
    "26": 0.500000,
    "27": 0.500000,
    "28": 1.721749,
    "29": 0.500000,
    "30": 0.522212,
    "31": 0.500000,
    "32": 1.721749,
    "33": 0.500000,
    "34": 1.636868,
    "35": 0.758723,
    "36": 1.701120,
    "37": 0.500000,
    "38": 1.567690,
    "39": 1.721749,
    "40": 1.468419,
    "41": 0.500000,
    "42": 1.721749,
    "43": 0.500000,
    "44": 0.516063,
    "45": 0.906963,
    "46": 1.371487,
    "47": 1.721749,
    "48": 0.657568,
    "49": 1.659522,
    "50": 0.663942,
    "51": 1.570949,
    "52": 1.721749,
    "53": 1.721749,
    "54": 1.721749,
    "55": 1.652932,
    "56": 0.942579,
}

data = dict(
    train=dict(
        dual_teacher_target_dir="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis2_v2c",
        dual_teacher_manifest="/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis2_v2c/manifest.json",
        # Override transform to include anchor fields
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='RandomDropout', dropout_ratio=0.2, dropout_application_ratio=0.2),
            dict(type='RandomRotate', angle=[-1, 1], axis='z', center=[0, 0, 0], p=0.5),
            dict(type='RandomRotate', angle=[-0.015625, 0.015625], axis='x', p=0.5),
            dict(type='RandomRotate', angle=[-0.015625, 0.015625], axis='y', p=0.5),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(type='ElasticDistortion', distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type='ChromaticAutoContrast', p=0.2, blend_factor=None),
            dict(type='ChromaticTranslation', p=0.95, ratio=0.05),
            dict(type='ChromaticJitter', p=0.95, std=0.05),
            dict(type='GridSample', grid_size=0.02, hash_type='fnv', mode='train', return_grid_coord=True),
            dict(type='SphereCrop', point_max=102400, mode='random'),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(type='Collect', keys=('coord', 'grid_coord', 'segment', 'color', 'mask', 'anchor_conf', 'anchor_teacher', 'anchor_mask'), feat_keys=('color', 'normal')),
        ],
    )
)

hooks = [
    dict(type="BackboneLoader", strict=False),
    dict(type="CheckpointLoader", strict=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver_MultiRegis", save_freq=None),
    dict(type="GFS_MultiregTrain_PreciseEvaluator", test_last=True),
]
