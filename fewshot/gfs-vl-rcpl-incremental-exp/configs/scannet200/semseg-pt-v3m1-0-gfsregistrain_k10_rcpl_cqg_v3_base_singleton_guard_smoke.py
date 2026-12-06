_base_ = ["semseg-pt-v3m1-0-gfsregistrain_k10_rcpl_cqg_v3_base_singleton_guard.py"]

k_shot = 10
batch_size = 1
num_worker = 0
epoch = 1
eval_epoch = 1
evaluate = False
regis_train_list = ["regis1"]

data_root = "/duqifei/duqifei/fewshot/data/ScanNet200"
vlm_3d_weight = "/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth"
backbone_weight = "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"

hooks = [
    dict(type="BackboneLoader", strict=False),
    dict(type="IterationTimer", warmup_iter=0),
    dict(type="InformationWriter"),
]

data = dict(
    _delete_=False,
    train=dict(
        data_root=data_root,
        lr_file="/duqifei/duqifei/fewshot/data/ScanNet200/smoke_train_lr.txt",
        k_shot=k_shot,
    ),
    regis1=dict(data_root=data_root, k_shot=k_shot),
    regis2=dict(data_root=data_root, k_shot=k_shot),
    regis3=dict(data_root=data_root, k_shot=k_shot),
    regis4=dict(data_root=data_root, k_shot=k_shot),
    regis5=dict(data_root=data_root, k_shot=k_shot),
    val=dict(data_root=data_root),
    test=dict(data_root=data_root),
)
