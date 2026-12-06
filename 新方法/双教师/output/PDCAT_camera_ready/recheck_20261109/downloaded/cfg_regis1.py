weight = ''
resume = False
evaluate = False
test_only = False
seed = 41452776
save_path = './exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902'
num_worker = 3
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
    dict(type='CheckpointLoader', strict=False),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='CheckpointSaver_MultiRegis', save_freq=None),
    dict(type='GFS_MultiregTrain_PreciseEvaluator', test_last=True)
]
train = dict(type='GFS_VL_DualTeacherAccum_Trainer')
test = dict(type='GFSSemSegTester', verbose=True)
CLASS_LABELS_BASE_NOVEL = [
    'floor', 'wall', 'door', 'chair', 'window', 'trash can', 'table',
    'ceiling', 'doorframe', 'cabinet', 'object', 'shelf', 'desk', 'sink',
    'picture', 'backpack', 'couch', 'box', 'pillow', 'bed', 'radiator',
    'mirror', 'whiteboard', 'lamp', 'curtain', 'toilet', 'book', 'monitor',
    'bookshelf', 'towel', 'tv', 'clothes', 'coffee table', 'office chair',
    'nightstand', 'bag', 'dresser', 'toilet paper', 'recycling bin',
    'kitchen cabinet', 'refrigerator', 'bathtub', 'telephone', 'plant',
    'stool', 'keyboard', 'shoe', 'jacket', 'shower curtain', 'armchair',
    'microwave', 'computer tower', 'bathroom vanity', 'kitchen counter',
    'shower wall', 'paper towel dispenser', 'file cabinet'
]
CLASS_LABELS_BASE = ('refrigerator', 'desk', 'curtain', 'bookshelf', 'bed',
                     'table', 'window', 'cabinet', 'door', 'chair', 'floor',
                     'wall')
w_orth = 0.1
enable_ogd = True
freeze_base = False
w_me = 0.2
me_mode = 'kl'
w_ce = 0.1
w_ce_bg = 0
ce_confidence_thresh = 1
vis = None
ps_thresh = 0.6
ai_thresh = 0.9
nb_mix_blks = 3
vlm_3d_weight = './pretrain_weights/sparseunet32_636.pth'
backbone_weight = './exp/scannet200/hop3d_formal_phase1_scannet200_5shot_gpu4567_20260701_run1/model/model_best.pth'
model = dict(
    type='RegisTrainSegmentor',
    num_base_classes=12,
    num_novel_classes=45,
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
data_root = 'data/ScanNet200'
k_shot = 5
regis_train_list = ['regis1']
data = dict(
    num_bases=12,
    num_base_novels=57,
    ignore_index=-1,
    names=[
        'floor', 'wall', 'door', 'chair', 'window', 'trash can', 'table',
        'ceiling', 'doorframe', 'cabinet', 'object', 'shelf', 'desk', 'sink',
        'picture', 'backpack', 'couch', 'box', 'pillow', 'bed', 'radiator',
        'mirror', 'whiteboard', 'lamp', 'curtain', 'toilet', 'book', 'monitor',
        'bookshelf', 'towel', 'tv', 'clothes', 'coffee table', 'office chair',
        'nightstand', 'bag', 'dresser', 'toilet paper', 'recycling bin',
        'kitchen cabinet', 'refrigerator', 'bathtub', 'telephone', 'plant',
        'stool', 'keyboard', 'shoe', 'jacket', 'shower curtain', 'armchair',
        'microwave', 'computer tower', 'bathroom vanity', 'kitchen counter',
        'shower wall', 'paper towel dispenser', 'file cabinet'
    ],
    train=dict(
        type='ScanNet200Dataset_DualTeacherAnchorTrain',
        split='train',
        data_root='data/ScanNet200',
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
        loop=1,
        dual_teacher_target_dir=
        '/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1_v2c',
        dual_teacher_manifest=
        '/chencen005/users/duqifei/open3dis_cache/dual_teacher_v4/f2_anchor_isb_regis1_v2c/manifest.json',
        dual_teacher_strict=True,
        dual_teacher_anchor_cache_size=8),
    regis1=dict(
        type='ScanNet200Dataset_REGIS',
        split='train',
        seed=10,
        k_shot=5,
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_REGIS',
        split='train',
        seed=20,
        k_shot=5,
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_REGIS',
        split='train',
        seed=30,
        k_shot=5,
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_REGIS',
        split='train',
        seed=40,
        k_shot=5,
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_REGIS',
        split='train',
        seed=50,
        k_shot=5,
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_TEST',
        split='val',
        data_root='data/ScanNet200',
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
        type='ScanNet200Dataset_TEST',
        split='val',
        data_root='data/ScanNet200',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='NormalizeColor')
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
custom_imports = dict(
    imports=['dual_teacher_v4.hop3d_extensions'], allow_failed_imports=False)
dual_teacher_accum_steps = 4
dual_teacher_expected_micro_batch = 2
anchor_w_alpha = 3.0
anchor_w_tau = 0.6
noise_class_ids = [
    12, 14, 15, 16, 17, 21, 23, 25, 26, 27, 29, 33, 34, 36, 37, 39, 46, 50, 53,
    54, 55, 56
]
noise_weight = 0.4
class_weight = dict({
    '0': 1.0,
    '1': 1.0,
    '2': 1.0,
    '3': 1.0,
    '4': 1.0,
    '5': 1.0,
    '6': 1.0,
    '7': 1.0,
    '8': 1.0,
    '9': 1.0,
    '10': 1.0,
    '11': 1.0,
    '12': 0.5,
    '13': 1.721749,
    '14': 1.641922,
    '15': 1.721749,
    '16': 0.5,
    '17': 0.5,
    '18': 0.762747,
    '19': 0.611234,
    '20': 0.5,
    '21': 1.018769,
    '22': 0.644936,
    '23': 0.5,
    '24': 1.721749,
    '25': 0.5,
    '26': 0.5,
    '27': 0.5,
    '28': 1.721749,
    '29': 0.5,
    '30': 0.522212,
    '31': 0.5,
    '32': 1.721749,
    '33': 0.5,
    '34': 1.636868,
    '35': 0.758723,
    '36': 1.70112,
    '37': 0.5,
    '38': 1.56769,
    '39': 1.721749,
    '40': 1.468419,
    '41': 0.5,
    '42': 1.721749,
    '43': 0.5,
    '44': 0.516063,
    '45': 0.906963,
    '46': 1.371487,
    '47': 1.721749,
    '48': 0.657568,
    '49': 1.659522,
    '50': 0.663942,
    '51': 1.570949,
    '52': 1.721749,
    '53': 1.721749,
    '54': 1.721749,
    '55': 1.652932,
    '56': 0.942579
})
num_worker_per_gpu = 3
batch_size_per_gpu = 2
batch_size_val_per_gpu = 1
batch_size_test_per_gpu = 1
