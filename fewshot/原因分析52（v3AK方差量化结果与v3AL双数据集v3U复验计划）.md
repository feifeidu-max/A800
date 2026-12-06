# 原因分析52（v3AK方差量化结果与v3AL双数据集v3U复验计划）

生成时间：2026-05-21

本文承接：
- `原因分析51（v3AJ低尾稳定化失败与v3AK方差量化计划）.md`
- `原因分析50（v3AI方差复跑结果与v3AJ低尾稳定化计划）.md`

统一口径：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
epoch = 20
eval_epoch = 20
后续实验只使用 GPU6/GPU7
```

## 1. 本轮结论

`v3AK / scannetpp_v3j_dual_repeat_gpu67` 已全部完成。两个队列分别在 GPU6/GPU7 上对 ScanNet++ 低尾 split `regis1/regis4/regis5` 做 `v3J base-singleton-guard` 独立复跑。

核心结论：
```text
regis4/regis5 已经从 v3AI 的低尾区间回到合理区间，说明它们主要是运行方差问题。
regis1 两次复跑几乎钉死在 HM=0.305，说明它不是普通随机低尾，而是稳定偏低。
ScanNet++ 当前真正需要诊断的是 regis1 的 Novel evidence 质量，而不是继续扩大 partial 候选数量。
v3J 仍然是主线；v3X adaptive retain 已被 v3AJ 否定，不继续扩跑。
```

这轮结果把问题从“ScanNet++ 整体不稳”收敛为：
```text
ScanNet++ regis1 的候选质量/类别覆盖存在稳定瓶颈。
```

## 2. v3AK 结果汇总

### 2.1 单次结果

| split | repeat | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| regis1 | r2 | 0.3549 | 0.5757 | 0.2077 | 0.3052 | 0.4865 | 0.7898 |
| regis1 | r3 | 0.3652 | 0.6078 | 0.2035 | 0.3050 | 0.4834 | 0.8068 |
| regis4 | r2 | 0.3792 | 0.6079 | 0.2267 | 0.3302 | 0.4894 | 0.8018 |
| regis4 | r3 | 0.3782 | 0.6090 | 0.2243 | 0.3278 | 0.4999 | 0.8101 |
| regis5 | r2 | 0.3968 | 0.6372 | 0.2365 | 0.3450 | 0.5099 | 0.8268 |
| regis5 | r3 | 0.3797 | 0.6068 | 0.2282 | 0.3317 | 0.5026 | 0.8045 |

### 2.2 按 split 均值

| split | mIoU mean | Base mean | Novel mean | HM mean | HM std | 判断 |
|---|---:|---:|---:|---:|---:|---|
| regis1 | 0.3600 | 0.5917 | 0.2056 | 0.3051 | 0.0001 | 稳定偏低 |
| regis4 | 0.3787 | 0.6084 | 0.2255 | 0.3290 | 0.0012 | 回到 paper 以上 |
| regis5 | 0.3882 | 0.6220 | 0.2324 | 0.3383 | 0.0066 | 稳定较好 |

低尾三 split 全部样本均值：
```text
mIoU/Base/Novel/HM = 0.3757/0.6074/0.2211/0.3241
```

相对 ScanNet++ paper：
```text
mIoU +0.0055
Base +0.0069
Novel +0.0045
HM +0.0059
```

因此，`v3J` 在 ScanNet++ 低尾三 split 的期望并不差；问题主要集中在 `regis1` 的稳定偏低。

## 3. 与前序实验的关系

### 3.1 v3AJ 的判断被强化

`v3AJ` 中 `v3X adaptive retain` 相对同轮 `v3J` 全面下降：
```text
regis1: HM -0.0165
regis4: HM -0.0391
regis5: HM -0.0094
```

`v3AK` 进一步说明：不需要通过扩大/保留更多 partial evidence 来救 `regis4/regis5`，因为它们在普通 `v3J` 复跑中已经回到合理区间。`v3X` 的失败不是因为实验不够多，而是方向不对。

### 3.2 v3J 的 ScanNet++ regis1 分布

历史上 ScanNet++ `regis1` 的 `v3J-like` 结果不是一直低：
```text
v3J first:          HM 0.3234
v3J rerun1:         HM 0.3334
v3J full5 official: HM 0.3273
v3AF pure repeat:   HM 0.3485
v3AG full5:         HM 0.3353
v3AI full5:         HM 0.3122
v3AJ repeat:        HM 0.2984
v3AK r2:            HM 0.3052
v3AK r3:            HM 0.3050
```

统计上：
```text
9 个 v3J-like regis1 样本：mean HM=0.3210，std=0.0158，min=0.2984，max=0.3485
早期 5 个样本 mean HM=0.3336
最近 4 个样本 mean HM=0.3052
recent - early = -0.0284
```

这说明 `regis1` 不是“天然不可做”，而是最近几轮训练路径稳定落到了一个低 Novel evidence 状态。

## 4. 深层原因分析

### 4.1 regis1 的瓶颈主要在 Novel evidence，而不是 Base 保护

`v3AK regis1 r2/r3` 的 Base 差异不小：
```text
r2 Base = 0.5757
r3 Base = 0.6078
```

但 Novel 和 HM 几乎不动：
```text
r2 Novel/HM = 0.2077/0.3052
r3 Novel/HM = 0.2035/0.3050
```

这说明即使 Base 上下波动，Novel 侧没有真正补上来，HM 也无法恢复。当前瓶颈不是“Base 太高压住 Novel”这么简单，而是 Novel 监督信号本身质量不足、覆盖不足或类别归因偏移。

### 4.2 候选数量不能解释成败

`v3AK regis1` 的训练统计：
```text
r2 rcpl_candidate_size = 0.8984，candidate_unknown = 1.5101，HM = 0.3052
r3 rcpl_candidate_size = 0.9442，candidate_unknown = 1.5857，HM = 0.3050
```

`v3AI regis1`：
```text
candidate_size = 1.0225，HM = 0.3122
```

`v3AG regis1`：
```text
candidate_size = 1.0417，HM = 0.3353
```

候选数量上升有时有帮助，但不是充分条件。决定结果的是候选落在哪些类、是否覆盖关键 Novel/边界类、以及这些候选是否被训练路径稳定使用。

### 4.3 类别级证据：最近低分主要掉在局部物体和薄结构

取早期高分组 `v3AF/v3AG/v3J_rerun1` 与最近低分组 `v3AJ/v3AK_r2/v3AK_r3` 对比，主要下降类别：
```text
bag:          high 0.2154 -> low 0.1294, -0.0860
trash can:    high 0.4884 -> low 0.4036, -0.0848
ceiling lamp: high 0.7373 -> low 0.6577, -0.0796
window:       high 0.4354 -> low 0.3683, -0.0671
box:          high 0.4564 -> low 0.3913, -0.0651
office chair: high 0.5926 -> low 0.5296, -0.0630
monitor:      high 0.7786 -> low 0.7195, -0.0591
blinds:       high 0.2425 -> low 0.1917, -0.0508
shelf:        high 0.3975 -> low 0.3502, -0.0473
cabinet:      high 0.4021 -> low 0.3581, -0.0440
sink:         high 0.4193 -> low 0.3777, -0.0416
keyboard:     high 0.2480 -> low 0.2098, -0.0382
```

这些类大多具有共同特征：
```text
局部物体、小物体、边界物体、薄结构、上下文依赖强。
```

它们对 partial evidence 的质量高度敏感。只要候选归因略偏，Novel/HM 就会明显受伤。

### 4.4 为什么下一步不继续 v3X，而回到 v3U

`v3X adaptive retain` 曾试图降低 `v3U` 的固定保留权重，并让 retain 自适应。但结果在 `v3AJ` 中系统性更差，说明“自适应保留更多 partial evidence”没有解决质量筛选问题。

相反，`v3U first` 曾经在 ScanNet++ regis1 上达到：
```text
mIoU/Base/Novel/HM = 0.3588/0.5515/0.2303/0.3250
```

它不是靠扩大所有候选，而是只恢复一个很窄的桶：
```text
dynamic singleton + static partial + static contains dynamic + teacher top2 agree
```

类别上，`v3U first` 相比最近低分组补回了：
```text
whiteboard:  +0.0842
window:      +0.0730
bag:         +0.0722
windowsill:  +0.0703
shelf:       +0.0664
monitor:     +0.0548
telephone:   +0.0532
blinds:      +0.0445
window frame:+0.0437
```

这些正好覆盖了 `regis1` 最近掉分的一部分关键类。因此 `v3U` 值得做一次干净的双数据集复验。

### 4.5 旧 v3U repeat 为什么不能引用

此前 `v3U repeat1` 训练已经完成，并保存了 `model_last.pth`，但评估阶段遇到：
```text
BrokenPipeError: [Errno 32] Broken pipe
```

两个数据集的 supervisor 都是：
```text
finished_without_success_marker
```

因此旧 repeat 没有可引用的官方 `Val result`。这不是 OOM，也不是训练中途失败，而是训练后 precise evaluation 阶段的进程/管道问题。下一轮需要用更稳定的后台挂起方式重跑，而不是把旧 repeat 当成有效结果。

## 5. 下一步行动：v3AL 双数据集 v3U clean repeat

新实验名：
```text
v3AL / v3u_regis1_dual_dataset_clean_repeat_gpu67
```

实验设计：

| 编号 | GPU | 数据集 | split | 方法 | 目的 |
|---|---:|---|---|---|---|
| v3AL-01 | 6 | ScanNet200 | regis1 | v3U static-partial soft-retain | 检查 v3U 是否保持 ScanNet200 通用性 |
| v3AL-02 | 7 | ScanNet++ | regis1 | v3U static-partial soft-retain | 检查 v3U 是否稳定修复 regis1 Novel/HM |

为什么这是双数据集实验，而不是 ScanNet++ 特异性优化：
```text
两个数据集使用同一个 v3U 配置。
不为 ScanNet++ 单独改阈值、权重或类别规则。
GPU6/GPU7 同时跑 ScanNet200 与 ScanNet++，以 ScanNet200 约束通用性。
如果 ScanNet++ 上涨但 ScanNet200 明显掉到 paper 以下，则 v3U 不升级为主线。
```

执行脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3al_v3u_regis1_dual_dataset_gpu67_20260521.sh
```

日志目录：
```text
/duqifei/duqifei/fewshot/logs/v3al_v3u_dual_dataset/
```

## 6. v3AL 判定标准

通过条件：
```text
ScanNet200 HM >= 0.4312，Novel >= 0.3167。
ScanNet++ HM >= 0.3182，Novel >= 0.2166。
ScanNet++ regis1 相比 v3AK recent mean HM=0.3051 至少提升 0.010。
两数据集都不能出现 v3X 那种 Base/Novel 同时系统性伤害。
```

强通过条件：
```text
ScanNet200 HM >= 0.438。
ScanNet++ HM >= 0.325。
ScanNet++ Novel >= 0.225。
```

失败条件：
```text
ScanNet++ HM 仍低于 0.3182：v3U first 降级为单次高点。
ScanNet200 HM 掉到 0.4312 以下：说明该机制有通用性风险。
ScanNet++ 只涨 Novel 但 Base 大幅坍塌，HM 不涨：不升级。
```

## 7. v3AL 后的路线

如果 v3AL 双数据集通过：
```text
做 v3U full5，且必须同时报告 ScanNet200/ScanNet++ mean/std。
```

如果 v3AL 只在 ScanNet++ 通过、ScanNet200 失败：
```text
不作为主线；回到候选审计，寻找更保守的 cross-dataset 机制。
```

如果 v3AL 两边都失败：
```text
确认 v3U first 是一次有利轨迹。
下一步不再训练型调参，转向 regis1 候选审计 logging：
重点记录 bag/trash can/ceiling lamp/window/box/office chair/monitor/blinds/shelf/cabinet/sink/keyboard 的候选覆盖、teacher top2 和 dynamic/static 一致性。
```

当前最重要的原则是：
```text
用 ScanNet++ regis1 暴露问题，但用 ScanNet200 + ScanNet++ 双数据集共同决定方法是否成立。
```
