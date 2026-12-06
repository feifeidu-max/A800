# S0-G 1-epoch smoke v2: vanilla PS + 原 GFS-VL 学生 + AI-off (with full eval hooks).
# Base on the vanilla k5 config so the evaluator/checkpoint hooks are present and
# the run yields a terminal Eval result (like S0-H). Smoke budget: 1 epoch, bs 2.
_base_ = [
    "semseg-pt-v3m1-0-gfsregistrain_k5.py"
]

enable_ai = False          # AI-off gate (gfs-vl-official GFS_VL_Trainer)
ps_thresh = 0.6
ai_thresh = 0.9

epoch = 1
eval_epoch = 1
regis_train_list = ["regis1"]
batch_size = 2
num_worker = 4

data_root = "/duqifei/duqifei/fewshot/data/ScanNet200"
vlm_3d_weight = "/duqifei/duqifei/fewshot/pretrain_weights/sparseunet32_636.pth"
backbone_weight = "/duqifei/duqifei/fewshot/exp/scannet200/ptv3_bk/model/model_best.pth"