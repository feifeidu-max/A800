# 阶段性实验汇报

版本：v5
日期：2026-05-07 19:55 CST
项目目录：`/mnt/sda1/feifei/FewShot/gfs-vl-official`

## 1. 本版结论

ScanNet200 RCPL 正式实验已经跑完，最终评估结果为：

```text
Final mIoU: 0.4806
BASE:       0.6583
NOVEL:      0.4332
hm_mIoU:    0.5226
```

换算成百分制：

```text
All / mIoU-A = 48.06
Base         = 65.83
Novel        = 43.32
HM           = 52.26
```

与原文 GFS-VL 5-shot ScanNet200 结果相比：

| 方法 | All / mIoU-A | Base | Novel | HM |
|---|---:|---:|---:|---:|
| 原文 GFS-VL 5-shot | 39.23 | 67.57 | 31.67 | 43.12 |
| 当前 RCPL 正式结果 | 48.06 | 65.83 | 43.32 | 52.26 |
| 差值 | +8.83 | -1.74 | +11.65 | +9.14 |

阶段性判断：当前方法出现了很强的正向信号，尤其是 Novel mIoU 和 HM 大幅提升；Base mIoU 有小幅下降，但下降幅度相对 Novel/HM 的收益是可接受的。Base 下降不是偶然现象，和当前 RCPL 的训练目标设计有关：RCPL 主要增强 novel 区域监督，但没有同步约束 base head 和 base/novel 边界。这个结果值得继续推进，但在写论文结论前还需要补一个本地公平 official GFS-VL baseline，避免只和论文表格结果比较。

## 2. 实验完成状态

### 2.1 ScanNet200 bs6 实验

实验目录：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
```

状态：

```text
训练到 epoch 15 附近 OOM，中断。
```

关键 checkpoint：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

该 checkpoint 记录 epoch 14，因此后续正确续训应从 `[15/20]` 开始。

### 2.2 ScanNet200 bs4 resume 实验

实验目录：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14
```

状态：

```text
已完成训练和最终评估。
```

进程状态：

```text
PID 8973 已退出。
```

最终 checkpoint：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs4_resume_from_bs6_e14/model/regis1_model_last.pth
```

保存时间：

```text
2026-05-07 19:25
```

最终评估日志：

```text
[2026-05-07 19:43:39] Val result:
mIoU/Base/Novel/HM/mAcc/allAcc 0.4806/0.6583/0.4332/0.5226/0.6216/0.8117

[2026-05-07 19:43:39] Eval result:
Final mIoU: 0.4806, BASE: 0.6583, NOVEL: 0.4332, hm_mIoU: 0.5226
```

## 3. 训练过程观察

bs4 resume 从 bs6 的 epoch 14 checkpoint 正确恢复：

```text
Resuming train at eval epoch: 14
Train: [15/20]
```

这说明本次不是重新训练，也不是只加载模型权重，而是恢复了 optimizer、scheduler、AMP scaler 和 epoch 状态。

续训期间每个 epoch 都保存了 `regis1_model_last.pth`，最后 6 个 epoch 的训练汇总如下：

| 时间 | loss | hard | partial | candidate | partial ratio | ignore ratio |
|---|---:|---:|---:|---:|---:|---:|
| 18:47 | 0.4509 | 0.2329 | 0.4360 | 1.8180 | 0.0331 | 0.5241 |
| 18:52 | 0.4700 | 0.2326 | 0.4748 | 1.8187 | 0.0340 | 0.5231 |
| 18:59 | 0.4481 | 0.2246 | 0.4470 | 1.7929 | 0.0338 | 0.5272 |
| 19:06 | 0.4553 | 0.2316 | 0.4475 | 1.7817 | 0.0336 | 0.5243 |
| 19:15 | 0.4483 | 0.2215 | 0.4535 | 1.7977 | 0.0337 | 0.5191 |
| 19:25 | 0.4096 | 0.2115 | 0.3963 | 1.8431 | 0.0340 | 0.5204 |

训练过程稳定，没有再次 OOM，也没有出现 loss 崩溃。

## 4. 结果分析

### 4.1 方法是否有效

从当前结果看，RCPL 对 Novel 类的提升非常明显：

```text
Novel: 31.67 -> 43.32, +11.65
HM:    43.12 -> 52.26, +9.14
All:   39.23 -> 48.06, +8.83
```

这正好对应 few-shot 场景最关心的目标：提升 novel 类泛化能力，同时让 Base/Novel 的综合平衡更好。

Base mIoU 从 67.57 降到 65.83，下降 1.74。这个下降存在，但没有像早期 formal epoch-1 那样明显崩掉，因此目前可以认为 RCPL 的 partial-label 信号没有严重破坏 base 类能力。

### 4.2 和前期结果的关系

| 实验 | All / mIoU-A | Base | Novel | HM | 结论 |
|---|---:|---:|---:|---:|---|
| 原文 GFS-VL 5-shot | 39.23 | 67.57 | 31.67 | 43.12 | 论文 baseline |
| RCPL smoke | 40.75 | 64.85 | 34.33 | 44.89 | 有正信号，但不公平 |
| RCPL formal epoch-1 | 37.13 | 61.73 | 30.57 | 40.89 | 太早，base 掉得明显 |
| RCPL bs4 resume final | 48.06 | 65.83 | 43.32 | 52.26 | 强正结果 |

早期 epoch-1 的结果偏低，不能代表最终表现。跑满后 Novel/HM 的提升非常明显，说明 RCPL 需要足够训练轮数才能发挥作用。

### 4.3 为什么 Base 会降低

Base 从 67.57 降到 65.83，下降 1.74。结合代码和日志看，主要原因不是训练失败，而是 RCPL 目标函数带来的可解释 trade-off。

第一，RCPL 的 partial-label supervision 只在未知/背景区域构造 novel 候选集合。代码里候选类别范围是：

```python
class_ids = torch.arange(
    self.cfg.data.num_bases,
    self.cfg.data.num_base_novels,
    device=label.device,
)
```

也就是说，RCPL 候选集只覆盖 novel 类，不覆盖 base 类。这会把一部分原本难分的未知区域更积极地推向 novel 头，直接提升 Novel mIoU，但也可能让原本边界模糊、和 novel 形态相似的 base 区域被 novel 概念吸走一点概率质量。

第二，当前额外损失为：

```python
loss = loss_hard + rcpl_beta_pl * loss_partial + loss_bar
rcpl_beta_pl = 0.5
rcpl_beta_anchor = 0.0
rcpl_beta_rep = 0.0
```

这意味着 novel partial-label loss 的权重不低，但 base-anchor / base-novel repulsion 没有启用。模型被鼓励在未知区域提高 novel 候选概率，同时没有额外机制把 base 分类头固定在原来的决策边界附近，所以 Base 轻微回落是合理的。

第三，训练日志显示 RCPL 确实持续参与训练：

```text
rcpl_candidate_size: 约 1.78-1.84
rcpl_partial_ratio: 约 0.033-0.034
rcpl_ignore_ratio: 约 0.52
```

这说明每轮都有一小部分点被作为 partial-label novel 监督。比例不大，所以 Base 没有大崩；但它持续存在 6 个续训 epoch，足以改变 novel/base 的边界。

第四，当前结果结构本身支持这个解释：

```text
Novel +11.65
HM    +9.14
Base  -1.74
```

如果是实现错误或灾难性遗忘，通常 Base 会大幅下降，HM 也未必提升。现在是 Novel 大涨、HM 大涨、Base 小降，更像是目标函数成功向 novel 泛化倾斜，同时略微牺牲了 base 稳定性。

第五，论文 baseline 不是本地同环境 baseline。Base 的 -1.74 目前只说明相对论文表格略低，还不能完全归因于 RCPL；数据处理、权重、测试实现、regis 划分和随机性都可能贡献一部分。因此必须补本地 official GFS-VL baseline。

### 4.4 需要谨慎的地方

当前结果很强，但仍需要补充两类验证：

1. 本地公平 official GFS-VL baseline。
2. 至少一个重复 seed 或不同 regis 的稳定性实验。

原因是当前对比基准主要来自论文表格，而本地数据、权重、预处理、测试代码和论文可能存在细微差异。为了论文表达更稳，下一步应在同一份本地数据、同一套测试脚本、同一 GPU/环境下跑 official GFS-VL。

## 5. 当前问题与原因判断

### 5.1 OOM 问题

bs6 在 GPU1 上仍然 OOM，说明显存压力不只是 GPU0 被占用导致，也和 RCPL 的相似度计算峰值有关。

当前最吃显存的位置是：

```text
target_calibrate_rcpl 中的一次性 cosine similarity
```

ScanNet++ smoke 也在同一位置 OOM：

```text
torch.cuda.OutOfMemoryError
target_calibrate_rcpl -> F.cosine_similarity
```

因此，后续如果要稳定扩展到 ScanNet++，需要优先把相似度计算改成 chunk 版本，而不是单纯继续降 batch size。

### 5.2 Base 小幅下降

Base 降 1.74，主要可能来自 RCPL partial-label 对 base/novel 边界的扰动，以及当前没有启用 base-anchor。当前下降可接受，但如果后续本地 baseline 或重复实验显示 Base 下降更大，应优先尝试：

```text
降低 rcpl_beta_pl
增强 base-anchor / base-aware regularization
收紧 RCPL 候选类别过滤阈值
启用 weighted partial-label，降低低置信候选的梯度影响
```

## 6. ScanNet++ 状态

ScanNet++ smoke 已确认：

1. 数据链路可进入训练。
2. 权重和配置入口可用。
3. 训练能跑到 `[1/1][236/712]`。
4. 最终在 `target_calibrate_rcpl` 的 cosine similarity 处 OOM。

结论：ScanNet++ 不是数据不可用，而是 RCPL 显存实现需要优化。

下一次 ScanNet++ smoke 不建议直接重跑原配置。建议先完成 chunk similarity，再使用：

```text
batch_size=1
rcpl_max_support_points=1024 或 2048
```

## 7. 文档与版本管理

阶段性汇报固定入口：

```text
docs/reports/STAGE_REPORT_LATEST.md
```

历史版本：

```text
docs/reports/archive/2026-05-07-v1-scannet200-initial.md
docs/reports/archive/2026-05-07-v2-current-bs6-scannetpp.md
docs/reports/archive/2026-05-07-v3-bs4-resume-running.md
docs/reports/archive/2026-05-07-v4-scannet200-final.md
```

指南文档：

```text
docs/guides/AUTO_RESUME_TRAINING_GUIDE.md
docs/guides/NEXT_ACTION_GUIDE.md
docs/guides/RESUME_TRAINING_GUIDE.md
docs/guides/SAVE_AND_ARCHIVE_GUIDE.md
```

## 8. 推荐项目树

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
│           ├── 2026-05-07-v2-current-bs6-scannetpp.md
│           └── 2026-05-07-v3-bs4-resume-running.md
├── pointcept/
├── scripts/
│   ├── auto_resume_train.py
│   ├── train.sh
│   └── test.sh
├── tools/
├── data -> ../data
├── pretrain_weights -> ../pretrain_weights
└── exp/                         # 不纳入 git
```

## 9. 后续实验计划

优先级从高到低：

### 9.1 立即保存当前状态

当前结果已经足够重要，需要先做 git 存档点。存档内容包括：

```text
RCPL 实现
resume config
自动监督训练脚本
阶段性报告与指南文档
```

不纳入 git：

```text
exp/
data/
pretrain_weights/
checkpoint 权重
训练日志大文件
```

### 9.2 补本地公平 baseline

目标：回答“RCPL 是否真的优于同环境 GFS-VL”，而不是只优于论文表格。

建议设置：

```text
dataset: scannet200
config: semseg-pt-v3m1-0-gfsregistrain_k5.py
regis: regis1
GPU: CUDA_VISIBLE_DEVICES=1
batch_size: 从 6 或 4 开始
epoch: 20
```

比较时只接受同一测试脚本输出的：

```text
mIoU / Base / Novel / HM
```

### 9.3 做 Base 保护消融

目标：保住 Novel/HM 的同时回收 Base。

建议三组小矩阵：

| 实验 | 改动 | 预期 |
|---|---|---|
| RCPL-beta03 | `rcpl_beta_pl=0.3` | 降低 novel partial loss 对 base 边界的挤压 |
| RCPL-BAR | `rcpl_beta_anchor=0.01`, `rcpl_beta_rep=0.01` | 约束 base head 漂移，拉开 base/novel head |
| RCPL-weighted | `rcpl_weighted_pl=True` | 降低低置信候选对梯度的干扰 |

建议先跑 1-3 epoch smoke，观察 Base/Novel 趋势，再决定是否跑满。

### 9.4 修复显存峰值

目标：让 ScanNet++ smoke 稳定通过，也让 ScanNet200 不再频繁依赖降 batch size。

实现方向：

```text
把 target_calibrate_rcpl 里一次性 F.cosine_similarity
改成 chunk similarity，默认 chunk_size=32768 或 65536。
```

该改动应保持候选集逻辑完全一致，只降低中间张量峰值显存。

### 9.5 迁移到 ScanNet++

修完 chunk similarity 后再做 ScanNet++ smoke：

```text
batch_size=1
rcpl_max_support_points=1024 或 2048
只跑 1 epoch smoke
```

如果 smoke 通过，再考虑正式迁移验证。

### 9.6 稳定性验证

在本地 baseline 和 Base 保护消融完成后，至少补一个：

```text
不同 regis
或不同 seed
```

如果多个 regis 都能保持 Novel/HM 提升，论文说服力会明显更强。

当前主结论可以写成：

```text
RCPL 在 ScanNet200 5-shot 上显著提升 novel 类分割性能和 harmonic mean，
但仍需本地公平 baseline 与重复实验支撑最终论文结论。
```
