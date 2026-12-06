# 原因分析50（v3AI方差复跑结果与v3AJ低尾稳定化计划）

生成时间：2026-05-21

本文承接：
- `原因分析49（v3AH低尾复跑反弹与v3AI方差十实验计划）.md`
- `原因分析48（v3AG-full5结果复盘与低尾稳定性下一步）.md`

统一口径继续固定：
```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
epoch = 20
eval_epoch = 20
只在 GPU6/GPU7 上继续挂实验，避免占用过多服务器资源
```

## 1. 本轮结论

`v3AI / v3j_full5_variance_repeat` 已完成。由于中途按资源约束改成只占 GPU6/GPU7，最终实验通过接力方式完成，10 个 `train.log` 均存在并可解析。

核心结论：
```text
ScanNet200 已经稳定站上 paper baseline，可以作为 v3J 主线的强证据。
ScanNet++ 仍然存在明显低尾，v3AI full5 HM 均值 0.3173，略低于 paper 0.3182。
因此当前问题不再是 v3J 是否整体有效，而是 ScanNet++ 上低尾 split 的弱监督候选质量和训练路径是否可稳定。
```

## 2. v3AI full5 结果

### 2.1 ScanNet200

| split | mIoU | Base | Novel | HM | HM-paper |
|---|---:|---:|---:|---:|---:|
| regis1 | 0.3969 | 0.6803 | 0.3214 | 0.4365 | +0.0053 |
| regis2 | 0.3991 | 0.6635 | 0.3286 | 0.4396 | +0.0084 |
| regis3 | 0.4103 | 0.6906 | 0.3356 | 0.4517 | +0.0205 |
| regis4 | 0.4038 | 0.6907 | 0.3273 | 0.4441 | +0.0129 |
| regis5 | 0.4021 | 0.6839 | 0.3269 | 0.4423 | +0.0111 |
| mean | 0.4024 | 0.6818 | 0.3280 | 0.4428 | +0.0116 |
| std | 0.0046 | 0.0100 | 0.0045 | 0.0051 | - |

ScanNet200 的关键点是：5 个 split 全部超过 paper HM，且 HM 标准差只有 `0.0051`。这说明 `v3J base-singleton-guard` 在 ScanNet200 上已经不是单点偶然高，而是稳定收益。

### 2.2 ScanNet++

| split | mIoU | Base | Novel | HM | HM-paper |
|---|---:|---:|---:|---:|---:|
| regis1 | 0.3771 | 0.6317 | 0.2073 | 0.3122 | -0.0060 |
| regis2 | 0.3804 | 0.6078 | 0.2288 | 0.3325 | +0.0143 |
| regis3 | 0.3805 | 0.6205 | 0.2205 | 0.3254 | +0.0072 |
| regis4 | 0.3588 | 0.5824 | 0.2098 | 0.3085 | -0.0097 |
| regis5 | 0.3581 | 0.5808 | 0.2096 | 0.3080 | -0.0102 |
| mean | 0.3710 | 0.6046 | 0.2152 | 0.3173 | -0.0009 |
| std | 0.0103 | 0.0203 | 0.0082 | 0.0099 | - |

ScanNet++ 的问题集中在 `regis1/regis4/regis5`。其中 `regis4/regis5` 同时低于 paper，`regis1` 是 Base 高但 Novel 低，说明不是整体崩盘，而是 novel 侧监督质量不足或训练路径不稳。

## 3. 与 v3AG/v3AH 对比

### 3.1 ScanNet200 趋势

| run | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 |
| v3AG full5 mean | 0.3990 | 0.6720 | 0.3262 | 0.4391 |
| v3AI full5 mean | 0.4024 | 0.6818 | 0.3280 | 0.4428 |

ScanNet200 从 v3AG 到 v3AI 继续提升，说明 v3AG 中的低尾 `regis4=0.4255` 不是主趋势。`v3AI regis4=0.4441` 虽不如 v3AH 的 `0.4535`，但已经稳定超过 paper。

### 3.2 ScanNet++ 趋势

| run | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 |
| v3AG full5 mean | 0.3787 | 0.6101 | 0.2245 | 0.3279 |
| v3AI full5 mean | 0.3710 | 0.6046 | 0.2152 | 0.3173 |

ScanNet++ 从 v3AG 到 v3AI 回落，且回落集中在低尾 split。`v3AH regis5` 曾反弹到 `0.3342`，但 `v3AI regis5` 又回落到 `0.3080`，说明 `regis5` 不是结构性必败，但低尾概率仍然高。

## 4. 低尾类别级证据

### 4.1 ScanNet++ regis4：v3AG -> v3AI

```text
HM: 0.3385 -> 0.3085, -0.0300
Base: 0.5981 -> 0.5824, -0.0157
Novel: 0.2361 -> 0.2098, -0.0263
```

主要下降类别：
```text
sink:         0.5196 -> 0.2211, -0.2985
ceiling lamp: 0.7484 -> 0.4915, -0.2569
window:       0.4697 -> 0.3115, -0.1582
office chair: 0.5832 -> 0.4654, -0.1178
ceiling:      0.8656 -> 0.7921, -0.0735
book:         0.1387 -> 0.0727, -0.0660
```

这不是所有类别一起下沉，而是少数局部物体/结构类大幅波动。

### 4.2 ScanNet++ regis5：v3AH -> v3AI

```text
HM: 0.3342 -> 0.3080, -0.0262
Base: 0.6280 -> 0.5808, -0.0472
Novel: 0.2277 -> 0.2096, -0.0181
```

主要下降类别：
```text
window:       0.4726 -> 0.2806, -0.1920
sink:         0.5478 -> 0.3718, -0.1760
table:        0.6320 -> 0.4666, -0.1654
shelf:        0.4765 -> 0.3702, -0.1063
ceiling lamp: 0.7825 -> 0.6880, -0.0945
cabinet:      0.4876 -> 0.3973, -0.0903
doorframe:    0.0965 -> 0.0134, -0.0831
```

这些类别大多依赖局部几何、稀疏点、边界和上下文，弱监督候选稍有偏移就会放大到 HM。

## 5. 训练统计解释

v3AI 的 RCPL 统计显示：
```text
ScanNet200:
partial_to_hard_ratio 大约 0.0059-0.0129
rcpl_effective_beta_pl = 0.1000
partial loss 被小比例注入，收益稳定且扰动较小

ScanNet++:
partial_to_hard_ratio 大约 0.0161-0.0407
rcpl_effective_beta_pl = 0.0500
rcpl_partial_loss_scale = 1.0000
候选数量 0.8892-1.0790，不足以单独解释 HM
```

关键观察：
```text
ScanNet++ regis5 的 v3AI candidate_size=1.0790，但 HM 仍只有 0.3080；
v3AH regis5 candidate_size=1.1610，HM=0.3342。
因此不是简单“候选越多越好”，而是候选质量、类别覆盖和训练路径共同决定结果。
```

这解释了为什么 v3J 能防止一部分 base-conflict singleton 误伤，但不能消除 ScanNet++ 的低尾方差。v3J 是保护机制，不是候选稳定器。

## 6. 当前判断

### 6.1 可以确认的部分

```text
v3J 在 ScanNet200 上已经稳定有效。
ScanNet++ 的 v3J 期望可能接近 paper，但单次 full5 不够稳。
v3AG 的高均值和 v3AI 的低均值都不能单独作为最终判断。
```

### 6.2 最大风险

```text
如果直接把 v3J 作为 ScanNet++ 主结果，低尾 split 会让 full5 mean 掉到 paper 附近甚至略低。
如果只选 v3AG 或 v3AH 的高点，则统计口径不可靠。
```

所以下一步不应该继续大规模重复全量 full5，也不应该马上引入重机制。更合理的是只针对低尾 split 做低成本稳定化验证。

## 7. 下一步行动：v3AJ 低尾稳定化验证

新实验名：
```text
v3AJ / scannetpp_lowtail_stability_gpu67
```

只使用 GPU6/GPU7。

实验设计：

| 编号 | GPU | 数据集 | split | 方法 | 目的 |
|---|---:|---|---|---|---|
| v3AJ-01 | 6 | ScanNet++ | regis1 | v3J exact repeat | 判断 regis1 是否只是低尾方差 |
| v3AJ-02 | 6 | ScanNet++ | regis4 | v3J exact repeat | 判断 regis4 低尾是否可自然反弹 |
| v3AJ-03 | 6 | ScanNet++ | regis5 | v3J exact repeat | 再次估计 regis5 低尾概率 |
| v3AJ-04 | 7 | ScanNet++ | regis1 | v3X adaptive retain | 测试轻量保留 partial evidence 是否补 Novel |
| v3AJ-05 | 7 | ScanNet++ | regis4 | v3X adaptive retain | 针对 regis4 局部类别低尾做稳定化 |
| v3AJ-06 | 7 | ScanNet++ | regis5 | v3X adaptive retain | 针对 regis5 高方差做稳定化 |

v3X 选择理由：
```text
v3X 基于 v3U static-partial soft-retain，但把 soft retain weight 降到 0.20；
它不是扩大所有候选，而是只对静态 partial evidence 做轻量保留；
理论上能补 ScanNet++ novel 侧弱监督，同时比 teacher/prototype 等重机制更不容易伤 Base。
```

判定标准：
```text
若 v3J repeat 自然反弹：ScanNet++ 主要是运行方差，后续报告 mean/std，并考虑多 seed 汇报。
若 v3X 在 regis1/4/5 上平均 HM 比同轮 v3J 高 >= 0.010：进入 v3X full5。
若 v3X 不能改善低尾：继续保留 v3J 为 ScanNet200 主线，ScanNet++ 需要另找候选质量稳定机制。
```

执行脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3aj_scannetpp_lowtail_gpu67_20260521.sh
```

日志目录：
```text
/duqifei/duqifei/fewshot/logs/v3aj_lowtail_stability/
```

