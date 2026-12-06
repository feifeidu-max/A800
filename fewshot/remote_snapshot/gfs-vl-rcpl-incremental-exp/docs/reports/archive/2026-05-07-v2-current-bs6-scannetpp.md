# 当前实验阶段性汇报

日期：2026-05-07
项目目录：`/mnt/sda1/feifei/FewShot/gfs-vl-official`

## 1. 本阶段目标

当前阶段围绕 `NEXT_ACTION_GUIDE.md` 执行，重点从“方法能否跑通”推进到“正式实验能否稳定跑满 + ScanNet++ 是否具备迁移验证条件”。

本阶段关注三件事：

1. ScanNet200 上的 RCPL 正式实验能否在 A40 GPU1 上稳定运行。
2. `batch_size=6` 是否能利用 GPU1 显存提升训练速度。
3. ScanNet++ 数据、权重、配置、训练入口是否可以完成 smoke test。

## 2. 当前运行中的实验

### 2.1 ScanNet200 RCPL bs6 正式实验

实验目录：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
```

启动方式：

```bash
CUDA_VISIBLE_DEVICES=1 sh scripts/train.sh \
  -p /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python \
  -d scannet200 \
  -c semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_regis1 \
  -n p4_hybrid_k5_regis1_gpu1_bs6_run3 \
  -g 1 \
  -o batch_size=6 \
  -o empty_cache=False
```

当前状态：

| 项目 | 状态 |
|---|---|
| 物理 GPU | GPU1 |
| PID | 16692 |
| batch size | 6 |
| 当前进度 | 已完成 epoch 3，进入 epoch 4 |
| 最新记录 | `Train: [4/20][1/200]` |
| checkpoint | 已保存 `model/regis1_model_last.pth` |
| 是否 OOM | 否 |

第 3 个 epoch 的训练汇总：

```text
Train result:
loss: 0.6025
loss_hard: 0.3126
loss_partial: 0.5798
loss_bar: 0.0000
rcpl_candidate_size: 1.7719
rcpl_singleton_ratio: 0.0116
rcpl_partial_ratio: 0.0370
rcpl_ignore_ratio: 0.5163
```

阶段判断：

1. 之前 formal run 的 OOM 大概率不是“46GB A40 完全不够”，而是 GPU0 被其他进程占用叠加 RCPL 峰值显存导致。
2. 在物理 GPU1 上，`batch_size=6` 已经稳定跑过多个 epoch，说明当前实现至少在 ScanNet200 上具备正式训练可行性。
3. GPU1 显存仍有余量，但当前已经是正式实验，不建议继续中途加大 batch size；保持 bs6 跑满更重要。

### 2.2 ScanNet++ RCPL smoke test

实验目录：

```text
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1
```

启动方式：

```bash
CUDA_VISIBLE_DEVICES=0 sh scripts/train.sh \
  -p /mnt/sda1/feifei/miniconda3/envs/pointcept/bin/python \
  -d scannetpp \
  -c semseg-pt-v3m1-0-gfsregistrain_k1_rcpl \
  -n scannetpp_k1_rcpl_smoke_gpu0_bs1 \
  -g 1 \
  -o epoch=1 \
  -o eval_epoch=1 \
  -o batch_size=1 \
  -o num_worker=2 \
  -o empty_cache=True \
  -o empty_cache_per_epoch=True
```

当前状态：

| 项目 | 状态 |
|---|---|
| 物理 GPU | GPU0 |
| PID | 57829 |
| epoch | 1 |
| batch size | 1 |
| 当前进度 | `Train: [1/1][79/712]` |
| 是否 OOM | 否 |
| 是否已进入训练 | 是 |

已确认通过的部分：

1. ScanNet++ 数据路径可读：`data/ScanNetpp`。
2. 训练 split 可读：`train_grid1mm_chunk6x6_stride3x3`，共 712 个训练样本。
3. VLM 权重加载成功：`pretrain_weights/sparseunet32_636.pth`。
4. ScanNet++ backbone 权重加载成功：`pretrain_weights/backbone_weights/scannetpp/model_best.pth`。
5. RCPL 训练入口可运行，已产生 `loss_hard`、`loss_partial`、`rcpl_candidate_size` 等诊断项。

阶段判断：

1. ScanNet++ 已经不再是“数据未准备”的状态，至少 smoke 训练链路已经打通。
2. 当前 smoke 还没有跑完 1 epoch，也还没有进入 evaluation，因此不能判断指标有效性。
3. 当前 smoke 绑定 GPU0，不影响 GPU1 上的 ScanNet200 bs6 正式实验。

## 3. GPU 使用情况

最近一次检查：

| GPU | 当前用途 | 已用显存 | 空闲显存 | 利用率 |
|---|---|---:|---:|---:|
| GPU0 | ScanNet++ smoke + 其他已有进程 | 约 36.7GB | 约 8.7GB | 约 94% |
| GPU1 | ScanNet200 bs6 正式实验 + 其他已有进程 | 约 33.4GB | 约 12.1GB | 约 100% |

关键结论：

1. ScanNet200 bs6 正式实验绑定在物理 GPU1。
2. ScanNet++ smoke 绑定在物理 GPU0。
3. 两个实验目前并行运行，互不抢同一张主实验卡。
4. 后续所有正式实验仍建议固定使用 `CUDA_VISIBLE_DEVICES=1`，避免误跑到 GPU0。

## 4. 与前一阶段相比的进展

前一阶段的问题：

1. formal RCPL 在 GPU0 上 OOM。
2. 只能拿 epoch-1 checkpoint 做不完整评估。
3. ScanNet++ 数据包当时疑似未完整，不能 smoke。

当前已经推进：

1. ScanNet200 正式实验改到 GPU1 后，`batch_size=6` 已稳定跑到 epoch 4。
2. 已确认保存 checkpoint，说明训练保存链路正常。
3. ScanNet++ 数据已解压并可被 dataloader 读取。
4. ScanNet++ smoke 已经进入训练阶段，权重和 RCPL 入口均可用。

## 5. 当前仍未完成的部分

### 5.1 ScanNet200

尚未完成：

1. bs6 正式实验还没有跑满 20 epoch。
2. 当前还没有最终 evaluation 指标。
3. 还没有补本地 official GFS-VL baseline，因此最终仍不能只和论文平均结果做结论。

需要等待的结果：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/train.log
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/test.log
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model/regis1_model_last.pth
```

### 5.2 ScanNet++

尚未完成：

1. smoke 还没有跑完 1 epoch。
2. smoke 还没有进入 validation/evaluation。
3. 当前只验证 k1 + regis 配置，不代表正式 ScanNet++ 实验结果。

需要等待的结果：

```text
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1/train.log
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1/test.log
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1/model/
```

## 6. 当前方法有效性的判断

截至当前时间点，不能更新最终有效性结论，但可以更新工程可行性结论。

工程可行性：

1. RCPL 在 ScanNet200 上可以以 bs6 运行。
2. RCPL 在 ScanNet++ 上可以完成模型构建、权重加载和训练启动。
3. 之前 OOM 问题已经通过固定 GPU1 与提高可用显存得到阶段性缓解。

方法有效性：

1. 仍以旧结果为准：smoke RCPL 有 novel/HM 正信号，但 formal epoch-1 低于原文。
2. 当前 bs6 正式实验必须跑出最终 evaluation 后，才能判断 RCPL 是否真正优于 GFS-VL baseline。
3. 即使 bs6 最终优于论文结果，也仍建议补本地 official GFS-VL baseline，保证对比公平。

## 7. 下一步动作

### 7.1 保持当前两个实验继续运行

不要中断：

```text
exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3
exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1
```

当前两个进程都没有 OOM，也没有路径错误。

### 7.2 等 ScanNet++ smoke 跑完

smoke 完成后优先检查：

1. 是否完成 1 epoch。
2. 是否成功保存 checkpoint。
3. 是否进入 evaluation。
4. 是否生成 `test.log` 或对应评估输出。

如果 smoke 在 evaluation 阶段 OOM，可以先不扩大训练，而是降低 test-time 设置或只保留训练链路验证结论。

### 7.3 等 ScanNet200 bs6 跑满或至少完成下一次 evaluation

当前配置 `epoch=20`、`eval_epoch=20`，正式指标通常要等 20 epoch 结束。

如果中途需要阶段性评估，可以手动对当前 `regis1_model_last.pth` 做 test，但不建议频繁打断训练。

### 7.4 bs6 完成后补本地 official GFS-VL baseline

建议用相同数据、相同 GPU1、相同 regis1，对 official GFS-VL 跑本地 baseline。

这样后续对比可以从：

```text
RCPL vs 论文 Table 2
```

升级为：

```text
RCPL vs 本地同环境 GFS-VL baseline
```

这个对后续论文写作更有说服力。

## 8. 常用监控命令

查看两个实验进程：

```bash
ps -p 16692,57829 -o pid,stat,etime,cmd
```

查看显卡状态：

```bash
nvidia-smi
```

查看 ScanNet200 bs6：

```bash
tail -40 exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/train.log
```

查看 ScanNet++ smoke：

```bash
tail -40 exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1/train.log
```

查看 checkpoint：

```bash
find exp/scannet200/p4_hybrid_k5_regis1_gpu1_bs6_run3/model \
  exp/scannetpp/scannetpp_k1_rcpl_smoke_gpu0_bs1/model \
  -maxdepth 1 -type f -printf '%p %s bytes\n'
```

## 9. 当前结论

当前阶段最重要的进展是：ScanNet200 正式实验已经不再卡在 OOM，bs6 在 GPU1 上稳定推进；ScanNet++ 也已经完成数据和权重链路验证，正在进行 smoke 训练。

下一阶段的关键不是继续改参数，而是先让这两个实验自然跑完，拿到完整日志、checkpoint 和 evaluation 结果，再决定是否调整 RCPL 的候选集强度、partial loss 权重或 base-anchor 约束。
