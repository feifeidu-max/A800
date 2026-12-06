# 阶段性实验汇报

版本：v3
日期：2026-05-07 18:38 CST
项目目录：`/mnt/sda1/feifei/FewShot/gfs-vl-official`

## 1. 本版结论

当前 ScanNet200 RCPL 正式实验已经从 `batch_size=6` 的 OOM 中恢复，使用 `batch_size=4` 从 epoch 14 checkpoint 正确续训。续训日志确认出现：

```text
Resuming train at eval epoch: 14
Train: [15/20]
```

这说明当前不是重新训练，也不是只加载模型权重，而是恢复了 optimizer、scheduler、AMP scaler 和 epoch 状态。

截至本报告记录时，续训进程仍在运行：

```text
PID: 8973
实验目录: exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14
进度: [15/20][141/300] 附近
物理 GPU: GPU1
显存状态: 约 41GB used / 4.4GB free
```

当前还没有最终 validation / test mIoU，因此暂时不能给出“方法最终有效或无效”的定论。能确认的是：bs4 续训链路正确，训练 loss 没有崩，显存压力较高但仍在运行。

## 2. 历史报告版本管理

后续阶段性实验汇报统一使用固定入口：

```text
docs/reports/STAGE_REPORT_LATEST.md
```

历史版本统一放在：

```text
docs/reports/archive/
```

当前已归档：

```text
docs/reports/archive/2026-05-07-v1-scannet200-initial.md
docs/reports/archive/2026-05-07-v2-current-bs6-scannetpp.md
```

原根目录报告文件只保留跳转说明：

```text
SCANNET200_STAGE_REPORT.md
CURRENT_EXPERIMENT_STAGE_REPORT.md
```

这样后续不再每次新建一个随机名字的阶段性汇报，而是更新 latest，并在必要节点复制一份到 archive。

## 3. 当前实验状态

### 3.1 ScanNet200 bs6 正式实验

实验目录：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
```

状态：

```text
已中断，原因是 CUDA OOM。
```

关键判断：

1. 该实验不是方法训练崩溃，而是在 `[15/20][188/200]` 附近显存不足。
2. 中断前最后可靠 checkpoint 为：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

3. checkpoint epoch 为 `14`，因此下一次正确续训应从 `[15/20]` 开始。

### 3.2 ScanNet200 bs4 resume 实验

实验目录：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14
```

启动方式：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. \
/mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python tools/train.py \
  --config-file configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py \
  --num-gpus 1 \
  --options \
  save_path=./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14 \
  resume=True \
  weight=./exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

当前状态：

| 项目 | 状态 |
|---|---|
| PID | `8973` |
| 物理 GPU | GPU1 |
| batch size | 4 |
| resume checkpoint | bs6 run3 的 `regis1_model_last.pth` |
| resume epoch | 14 |
| 当前进度 | `[15/20][141/300]` 附近 |
| 是否 OOM | 暂无 |
| 是否已有最终指标 | 暂无 |

当前训练日志片段显示 loss 仍在正常波动，例如：

```text
loss: 0.3968
loss_hard: 0.1969
loss_partial: 0.3999
rcpl_candidate_size: 1.5711
rcpl_partial_ratio: 0.0486
rcpl_ignore_ratio: 0.4639
```

阶段判断：

1. bs4 比 bs6 更稳，但显存仍接近 A40 上限。
2. 每个 epoch iteration 从 bs6 的 200 增加到 bs4 的 300，训练会变慢。
3. 当前优先级是让它完整跑到 epoch 20，并拿到最终评估结果。

## 4. 续训踩坑与修复

本次已经明确一个关键坑：不能在跨实验目录、跨 batch size、从 `regis1_model_last.pth` 恢复时直接套用：

```bash
scripts/train.sh -r true
```

原因：

1. `scripts/train.sh -r true` 会强制使用新实验目录下的 `config.py`。
2. 它还会强制把 checkpoint 指向新实验目录下的 `model/model_last.pth`。
3. 当前 MultiRegis 保存的实际文件名是 `regis1_model_last.pth`。
4. 原始训练 config 里的 `BackboneLoader` 会在 resume 时覆盖 checkpoint backbone。

正确做法是使用专门的 resume config：

```text
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py
```

核心差异：

```python
hooks = [
    dict(type="CheckpointLoader", strict=False),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="CheckpointSaver_MultiRegis", save_freq=None),
    dict(type="GFS_MultiregTrain_PreciseEvaluator", test_last=True),
]
```

详细手册见：

```text
docs/guides/RESUME_TRAINING_GUIDE.md
```

## 5. 自动监督训练脚本

已新增上层监督脚本：

```text
scripts/auto_resume_train.py
```

配套说明：

```text
docs/guides/AUTO_RESUME_TRAINING_GUIDE.md
```

用途：

1. 启动 `tools/train.py`。
2. 固定物理 GPU，例如 `--gpu 1` 对应 `CUDA_VISIBLE_DEVICES=1`。
3. 监控训练输出和 `train.log`。
4. 检测 CUDA OOM。
5. 自动停止当前训练进程组。
6. 自动生成 `CheckpointLoader` resume config。
7. 按 `--bs-list 6,4,3,2,1` 降低 batch size 后续训。

注意：该脚本不会自动接管当前已经在跑的手动 bs4 进程。后续新长训练建议从这个脚本启动。

## 6. ScanNet++ 状态

ScanNet++ 前面已经完成过 smoke 入口验证，说明数据、权重和训练入口具备初步可运行性。但当前主线仍是 ScanNet200：

1. 先让 ScanNet200 RCPL bs4 续训跑满。
2. 拿到最终 mIoU、Base、Novel、HM。
3. 再决定 ScanNet++ 是做 smoke 扩展还是正式迁移验证。

现阶段不建议把 GPU1 从 ScanNet200 主实验中抢走。

## 7. 当前对方法有效性的判断

已有参考结果：

| 来源 | All / mIoU-A | Base | Novel | HM | 备注 |
|---|---:|---:|---:|---:|---|
| 原文 GFS-VL 5-shot | 39.23 | 67.57 | 31.67 | 43.12 | 论文结果 |
| RCPL smoke | 40.75 | 64.85 | 34.33 | 44.89 | 有正信号，但不是公平正式设置 |
| RCPL formal epoch-1 | 37.13 | 61.73 | 30.57 | 40.89 | 早期结果，base 掉得明显 |
| 当前 bs4 resume | 待评估 | 待评估 | 待评估 | 待评估 | 正在从 epoch 15 继续 |

当前最重要的问题不是再看单步训练 loss，而是等待完整评估：

1. Novel mIoU 是否超过原文 31.67。
2. HM 是否超过原文 43.12。
3. Base mIoU 是否仍明显下降。
4. 如果 Novel 提升但 Base 掉太多，下一步优先调低 `rcpl_beta_pl` 或增强 base-anchor。

## 8. 推荐项目树

整理后的文档和实验结构建议如下：

```text
gfs-vl-official/
├── README.md
├── RCPL_EXPERIMENTS.md
├── configs/
│   └── scannet200/
│       ├── semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1.py
│       └── semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1_resume_bs4.py
├── docs/
│   ├── GFS_VL.png
│   ├── guides/
│   │   ├── AUTO_RESUME_TRAINING_GUIDE.md
│   │   ├── NEXT_ACTION_GUIDE.md
│   │   ├── RESUME_TRAINING_GUIDE.md
│   │   └── SAVE_AND_ARCHIVE_GUIDE.md
│   └── reports/
│       ├── STAGE_REPORT_LATEST.md
│       └── archive/
│           ├── 2026-05-07-v1-scannet200-initial.md
│           └── 2026-05-07-v2-current-bs6-scannetpp.md
├── pointcept/
├── scripts/
│   ├── auto_resume_train.py
│   ├── train.sh
│   └── test.sh
├── tools/
├── data -> ../data
├── pretrain_weights -> ../pretrain_weights
└── exp/                         # 不纳入 git
    ├── scannet200/
    │   ├── p4_hybrid_k5_regis1_gpu1_bs6_run3/
    │   └── p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/
    └── scannetpp/
```

根目录建议只保留少量入口文档。阶段报告、行动指南、保存手册、续训手册统一放进 `docs/`。

## 9. 后续执行清单

1. 保持当前 bs4 resume 训练继续运行，不要中断。
2. 等待 epoch 15 保存 checkpoint，确认：

```bash
ls -lh exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/model
```

3. 跑完 epoch 20 后解析最终指标。
4. 将最终指标补写到 `docs/reports/STAGE_REPORT_LATEST.md`。
5. 必要时把当前 latest 复制到 archive，例如：

```bash
cp docs/reports/STAGE_REPORT_LATEST.md docs/reports/archive/2026-05-07-v3-bs4-resume.md
```

6. 下一次长训练使用：

```bash
scripts/auto_resume_train.py
```
