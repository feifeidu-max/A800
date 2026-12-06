weight = ''
resume = False
evaluate = False
test_only = False
seed = 54259068
save_path = './exp/scannetpp/dualteach_pp_k5_regis2_bs2accum4_20260902'
num_worker = 15
batch_size = 2
batch_size_val = None
batch_size_test = None
epoch = 80
eval_epoch = 80
sync_bn = False
enable_amp = True
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = False
mix_prob = 0
param_dicts = [
    dict(keyword='backbone', lr=5e-05),
    dict(keyword='base_proto', lr=0.0001),
    dict(keyword='classifier.0', lr=0.0001),
    dict(keyword='classifier.2', lr=0.0001),
    dict(keyword='classifier.4', lr=0.0001)
]
hooks = [
    dict(type='BackboneLoader', strict=False),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='CheckpointSaver_MultiRegis', save_freq=None),
    dict(type='GFS_MultiregTrain_PreciseEvaluator', test_last=True)
]
train = dict(type='GFS_VL_DualTeacherAccum_Trainer')
test = dict(type='GFSSemSegTester', verbose=True)
CLASS_LABELS_BASE_NOVEL = [
    'wall', 'floor', 'door', 'ceiling', 'table', 'window', 'box',
    'ceiling lamp', 'light switch', 'cabinet', 'chair', 'heater', 'monitor',
    'whiteboard', 'office chair', 'bottle', 'doorframe', 'keyboard',
    'window frame', 'mouse', 'paper', 'blinds', 'trash can', 'telephone',
    'book', 'shelf', 'sink', 'windowsill', 'bag', 'smoke detector'
]
CLASS_LABELS_BASE = [
    'wall', 'floor', 'door', 'ceiling', 'table', 'window', 'box',
    'ceiling lamp', 'light switch', 'cabinet', 'chair', 'heater'
]
custom_imports = dict(
    imports=['dual_teacher_v4.hop3d_extensions'], allow_failed_imports=False)
dual_teacher_accum_steps = 4
noise_class_ids = [16, 18]
noise_weight = 0.4
enable_ogd = True
freeze_base = False
w_me = 0.2
me_mode = 'kl'
w_ce = 0.1
w_ce_bg = 0
ce_confidence_thresh = 1
w_orth = 1.0
vis = None
ps_thresh = 0.6
ai_thresh = 0.95
nb_mix_blks = 3
vlm_3d_weight = './pretrain_weights/sparseunet32_636.pth'
backbone_weight = './exp/scannetpp/OGD_phase1_256/model/model_best.pth'
model = dict(
    type='RegisTrainSegmentor',
    num_base_classes=12,
    num_novel_classes=18,
    backbone_out_channels=256,
    freeze_base=False,
    backbone=dict(
        type='PT-v3m1',
        in_channels=6,
        order=['z', 'z-trans', 'hilbert', 'hilbert-trans'],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(256, 256, 256, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        cls_mode=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=('ScanNet', 'S3DIS', 'Structured3D')),
    criteria=[dict(type='CrossEntropyLoss', loss_weight=1.0, ignore_index=-1)])
optimizer = dict(type='Adam', lr=0.001)
scheduler = dict(type='MultiStepLR', milestones=[50, 100], gamma=0.5)
data_root = 'data/ScanNetpp'
k_shot = 5
regis_train_list = ['regis2']
data = dict(
    num_bases=12,
    num_base_novels=30,
    ignore_index=-1,
    names=[
        'wall', 'floor', 'door', 'ceiling', 'table', 'window', 'box',
        'ceiling lamp', 'light switch', 'cabinet', 'chair', 'heater',
        'monitor', 'whiteboard', 'office chair', 'bottle', 'doorframe',
        'keyboard', 'window frame', 'mouse', 'paper', 'blinds', 'trash can',
        'telephone', 'book', 'shelf', 'sink', 'windowsill', 'bag',
        'smoke detector'
    ],
    train=dict(
        type='ScanNetPPDataset_DualTeacherAnchorTrain',
        dual_teacher_target_dir=
        '/chencen005/users/duqifei/open3dis_cache/scannetpp_full/anchor_pp/v3c/k5_regis2',
        dual_teacher_manifest=
        '/chencen005/users/duqifei/open3dis_cache/scannetpp_full/anchor_pp/v3c/manifest_k5_regis2.json',
        dual_teacher_strict=True,
        dual_teacher_anchor_cache_size=8,
        split='train_grid1mm_chunk6x6_stride3x3',
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='RandomDropout',
                dropout_ratio=0.2,
                dropout_application_ratio=0.2),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.5),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(
                type='ElasticDistortion',
                distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type='ChromaticAutoContrast', p=0.2, blend_factor=None),
            dict(type='ChromaticTranslation', p=0.95, ratio=0.05),
            dict(type='ChromaticJitter', p=0.95, std=0.05),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='SphereCrop', point_max=102400, mode='random'),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'mask',
                      'anchor_conf', 'anchor_teacher', 'anchor_mask'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False,
        loop=1),
    regis1=dict(
        type='ScanNetPPDataset_REGIS',
        split='train_grid1mm_chunk6x6_stride3x3',
        seed=10,
        k_shot=5,
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'name'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    regis2=dict(
        type='ScanNetPPDataset_REGIS',
        split='train_grid1mm_chunk6x6_stride3x3',
        seed=20,
        k_shot=5,
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'name'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    regis3=dict(
        type='ScanNetPPDataset_REGIS',
        split='train_grid1mm_chunk6x6_stride3x3',
        seed=30,
        k_shot=5,
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'name'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    regis4=dict(
        type='ScanNetPPDataset_REGIS',
        split='train_grid1mm_chunk6x6_stride3x3',
        seed=40,
        k_shot=5,
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'name'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    regis5=dict(
        type='ScanNetPPDataset_REGIS',
        split='train_grid1mm_chunk6x6_stride3x3',
        seed=50,
        k_shot=5,
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'name'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    val=dict(
        type='ScanNetPPDataset_TEST',
        split='val',
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color'),
                feat_keys=('color', 'normal'))
        ],
        test_mode=False),
    test=dict(
        type='ScanNetPPDataset_TEST',
        split='val',
        data_root='data/ScanNetpp',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='NormalizeColor'),
            dict(type='Copy', keys_dict=dict(segment='origin_segment')),
            dict(
                type='GridSample',
                grid_size=0.01,
                hash_type='fnv',
                mode='train',
                keys=('coord', 'color', 'normal', 'segment'),
                return_inverse=True)
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='test',
                keys=('coord', 'color', 'normal'),
                return_grid_coord=True),
            crop=dict(type='SphereCrop', point_max=102400, mode='all'),
            post_transform=[
                dict(type='CenterShift', apply_z=False),
                dict(type='ToTensor'),
                dict(
                    type='Collect',
                    keys=('coord', 'grid_coord', 'index', 'color'),
                    feat_keys=('color', 'normal'))
            ],
            aug_transform=[[{
                'type': 'RandomRotateTargetAngle',
                'angle': [0],
                'axis': 'z',
                'center': [0, 0, 0],
                'p': 1
            }]])))
