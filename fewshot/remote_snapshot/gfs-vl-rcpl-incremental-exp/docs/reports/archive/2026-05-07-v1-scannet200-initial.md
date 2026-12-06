# ScanNet200 阶段性实验汇报

日期：2026-05-07

## 1. 当前阶段目标

本阶段围绕 GFS-VL 官方代码，在 ScanNet200 上实现并初步验证计划中的 RCPL 类创新方法。目标是以原文 GFS-VL 作为 baseline，判断当前方法是否能够提升 novel 类泛化能力，并明确下一步正式实验需要补齐的内容。

当前重点不是最终论文结果，而是完成以下阶段性验证：

1. 环境、数据、权重和官方代码链路是否打通。
2. RCPL 方法是否可以正常训练和评估。
3. ScanNet200 上是否出现超过或接近原文 GFS-VL 的有效信号。
4. 当前实验失败点和后续修复方向是否明确。

## 2. 已完成工作

### 2.1 数据与权重

当前项目目录：

```text
/mnt/sda1/feifei/FewShot/gfs-vl-official
```

已配置的关键路径：

```text
data -> ../data
pretrain_weights -> ../pretrain_weights
```

已完成内容：

1. ScanNet200 processed dataset 已放置在：

```text
/mnt/sda1/feifei/FewShot/data/ScanNet200
```

2. RegionPLC 3D VLM 权重已准备：

```text
/mnt/sda1/feifei/FewShot/pretrain_weights/sparseunet32_636.pth
```

3. ScanNet200 backbone 权重已链接：

```text
/mnt/sda1/feifei/FewShot/pretrain_weights/backbone_weights/scannet200/model_best.pth
```

4. ScanNet++ backbone 权重已准备，ScanNet++ 数据仍属于后续阶段任务，本汇报主要分析 ScanNet200。

### 2.2 环境与依赖

实验使用 conda 环境：

```text
pointcept
```

已完成 CUDA 扩展编译和依赖修复，包括：

1. `libs/pointops`
2. `libs/pointops2`
3. `pointcept/models/PLA`
4. `pointcept/models/PLA/pcseg/external_libs/softgroup_ops`

导入检查已通过，说明训练和测试依赖基本可用。

### 2.3 代码实现

当前主要实现位于：

```text
pointcept/engines/train.py
```

新增训练器：

```text
GFS_VL_RCPL_Trainer
```

核心功能包括：

1. 基于 support prototype 计算 RCPL 校准目标。
2. 构造 candidate mask、hard target、partial point mask。
3. 引入 partial-label loss：

```text
-log(sum candidate probabilities)
```

4. 记录 RCPL 诊断指标：

```text
loss_hard
loss_partial
loss_bar
rcpl_candidate_size
rcpl_singleton_ratio
rcpl_partial_ratio
rcpl_ignore_ratio
```

已新增或使用的 ScanNet200 配置包括：

```text
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_bar.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_rcpl.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p1_fixed_regis1.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p2_support_regis1.py
configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_p3_neg_regis1.py
```

此外，已修复官方 `BackboneLoader` 对 ScanNet200 checkpoint 的 shape mismatch 问题。原始 checkpoint 的 `seg_head` 为 `[200, 64]`，few-shot 模型的 `seg_head` 为 `[12, 64]`，即使 `strict=False` 也会因尺寸不匹配报错。当前已在加载时过滤不兼容 key。

## 3. 当前实验记录

### 3.1 Smoke Run

实验名：

```text
smoke_rcpl_k5_regis1_loaderfix
```

日志文件：

```text
exp/scannet200/smoke_rcpl_k5_regis1_loaderfix/train.log
```

该实验是 1 epoch、batch size 1 的链路验证，不是公平最终结果。

最终评估结果：

| 实验 | mIoU-A | mIoU-B | mIoU-N | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|
| smoke RCPL 5-shot regis1 | 40.75 | 64.85 | 34.33 | 44.89 | 51.17 | 80.93 |

该结果说明：

1. RCPL 训练和评估链路已完整打通。
2. 方法没有出现 collapse。
3. novel mIoU 达到 34.33，超过原文 GFS-VL 5-shot 的 31.67，说明存在有效信号。
4. 由于实验设置不是正式设置，不能作为最终对比结论。

### 3.2 Formal Run

实验名：

```text
p4_hybrid_k5_regis1
```

训练日志：

```text
exp/scannet200/p4_hybrid_k5_regis1/train.log
```

测试日志：

```text
exp/scannet200/p4_hybrid_k5_regis1/test.log
```

训练命令使用正式配置启动 20 epoch，但实际在第 2 个 epoch 中断：

```text
Train: [2/20][536/600]
```

中断原因：

```text
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.59 GiB.
```

报错位置：

```text
pointcept/engines/train.py
target_calibrate_rcpl
F.cosine_similarity(...)
```

由于训练中断，只能评估 epoch 1 保存的 checkpoint：

```text
exp/scannet200/p4_hybrid_k5_regis1/model/regis1_model_last.pth
```

epoch 1 checkpoint 评估结果：

| 实验 | epoch | mIoU-A | mIoU-B | mIoU-N | HM | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|---:|
| formal RCPL 5-shot regis1 | 1 | 37.13 | 61.73 | 30.57 | 40.89 | 50.28 | 78.03 |

## 4. 与原文 GFS-VL Baseline 对比

原文 GFS-VL 在 ScanNet200 5-shot 设置下的 Table 2 结果如下：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| GFS-VL 原文 5-shot | 67.57 | 31.67 | 39.23 | 43.12 |

与当前实验结果对比：

| 方法 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| GFS-VL 原文 5-shot | 67.57 | 31.67 | 39.23 | 43.12 |
| formal RCPL epoch 1 | 61.73 | 30.57 | 37.13 | 40.89 |
| 差值 | -5.84 | -1.10 | -2.10 | -2.23 |
| smoke RCPL epoch 1 | 64.85 | 34.33 | 40.75 | 44.89 |
| 差值 | -2.72 | +2.66 | +1.52 | +1.77 |

## 5. 阶段性结论

### 5.1 当前方法是否有效

当前结论是：RCPL 方法在 ScanNet200 上有有效信号，但还不能正式宣称超过原文 GFS-VL。

原因如下：

1. smoke 结果中 novel mIoU 和 HM 均超过原文 GFS-VL，说明方法方向存在潜力。
2. formal epoch 1 checkpoint 的 novel mIoU 为 30.57，只比原文 31.67 低 1.10，说明 novel 类学习没有明显失败。
3. formal epoch 1 的 base mIoU 为 61.73，低于原文 67.57，导致 HM 低于原文。
4. formal run 没有跑满 20 epoch，无法判断完整训练后是否超过 baseline。

因此，当前更准确的表述是：

```text
RCPL 在 ScanNet200 上已经验证了可训练性，并显示出提升 novel 类的潜力；
但目前正式训练因 OOM 中断，尚不能形成最终有效性结论。
```

### 5.2 当前主要问题

当前主要瓶颈不是实验链路，而是显存稳定性。

OOM 发生在 `target_calibrate_rcpl` 中计算点级特征和 support prototype 的 cosine similarity 时。该操作会随当前 scene 点数和类别数增长产生较大中间张量，在 GPU0 同时存在其他进程时更容易触发 OOM。

此外，从 formal epoch 1 的结果看，base 类性能下降较明显，需要重点关注：

1. RCPL partial-label loss 是否对 base 类产生干扰。
2. pseudo-label candidate 是否过宽，导致训练目标不够确定。
3. hard target 和 partial target 的 loss 权重是否需要重新平衡。
4. 是否需要启用或加强 base-anchor regularization。

### 5.3 当前结果的积极信号

尽管 formal run 未跑满，当前仍有三个积极信号：

1. smoke run 的 novel mIoU 达到 34.33，超过原文 GFS-VL 5-shot 的 31.67。
2. formal epoch 1 的 novel mIoU 为 30.57，已经接近原文 31.67。
3. 多个 novel 类在 formal epoch 1 中已有较高 IoU，例如：

| Novel 类别 | IoU |
|---|---:|
| ceiling | 91.19 |
| toilet | 87.96 |
| bathtub | 77.76 |
| tv | 75.25 |
| couch | 72.34 |
| coffee table | 68.71 |
| monitor | 64.64 |
| trash can | 62.15 |

这说明 RCPL 并不是单纯提高 base 类或产生随机收益，而是确实在部分 novel 类上有较强学习效果。

## 6. 下一步计划

### 6.1 优先修复 OOM

建议优先修改 `target_calibrate_rcpl` 中的 similarity 计算方式：

1. 对点级特征分块计算 cosine similarity。
2. 避免一次性构造过大的 `[num_points, num_classes, feature_dim]` 中间张量。
3. 对超大 scene 启用 chunk size，例如 32768 或 65536。
4. 必要时在配置中加入：

```text
rcpl_similarity_chunk_size = 32768
```

修复后重新启动 formal 20 epoch 训练。

### 6.2 补齐公平 baseline

为了严谨判断创新是否有效，需要在本地跑一组 official GFS-VL baseline，使用相同：

1. ScanNet200 dataset。
2. backbone weight。
3. 3D VLM weight。
4. regis1 split。
5. batch size 和训练 epoch。

推荐 baseline 实验名：

```text
b0_gfsvl_k5_regis1
```

这样可以排除硬件、数据预处理、权重路径和环境差异。

### 6.3 跑满 RCPL 主实验

修复 OOM 后，重新跑：

```text
p4_hybrid_k5_regis1
```

若资源允许，至少补齐：

1. `regis1` 正式 20 epoch。
2. `regis1` official GFS-VL baseline。
3. `p1_fixed`、`p2_support`、`p3_neg` 三个消融中的优先项。

### 6.4 调参方向

如果跑满后仍出现 base mIoU 明显下降，建议依次尝试：

1. 降低 `rcpl_beta_pl`，例如从 0.5 降到 0.3。
2. 减小 `rcpl_k_max`，例如从 3 降到 2。
3. 启用 `rcpl_beta_anchor`，例如 0.01 或 0.05。
4. 提高 candidate threshold，减少错误 partial labels。
5. 对 partial-label loss 只作用于 novel-like 区域，降低对 base 区域的干扰。

## 7. 当前阶段可写入论文或组会的表述

可以谨慎表述为：

```text
我们已在 GFS-VL 官方代码基础上完成 RCPL 原型实现，并在 ScanNet200 5-shot regis1 上完成链路验证。
初步结果显示，RCPL 在 smoke 设置下可将 novel mIoU 从原文 GFS-VL 的 31.67 提升到 34.33，
HM 从 43.12 提升到 44.89，说明方法具有提升 novel 类泛化能力的潜力。
然而，正式 20 epoch 训练当前在第 2 个 epoch 因 similarity 计算显存开销过大而中断；
epoch 1 checkpoint 的正式评估结果为 mIoU-A 37.13、mIoU-B 61.73、mIoU-N 30.57、HM 40.89，
尚未超过原文 GFS-VL。因此下一阶段将优先优化 RCPL similarity 计算的显存占用，
并补齐同设置 official GFS-VL baseline 与完整 20 epoch RCPL 结果。
```

## 8. 关键日志位置

```text
exp/scannet200/smoke_rcpl_k5_regis1_loaderfix/train.log
exp/scannet200/p4_hybrid_k5_regis1/train.log
exp/scannet200/p4_hybrid_k5_regis1/test.log
```

关键结果行：

```text
smoke:
Val result: mIoU/Base/Novel/HM/mAcc/allAcc 0.4075/0.6485/0.3433/0.4489/0.5117/0.8093
Eval result: Final mIoU: 0.4075, BASE: 0.6485, NOVEL: 0.3433, hm_mIoU: 0.4489

formal epoch 1:
Val result: mIoU/Base/Novel/HM/mAcc/allAcc 0.3713/0.6173/0.3057/0.4089/0.5028/0.7803
Eval result: Final mIoU: 0.3713, BASE: 0.6173, NOVEL: 0.3057, hm_mIoU: 0.4089

formal run failure:
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.59 GiB.
```
