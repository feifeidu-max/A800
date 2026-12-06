# 原因分析51（v3AJ低尾稳定化失败与v3AK方差量化计划）

生成时间：2026-05-21

本文承接：
- `原因分析50（v3AI方差复跑结果与v3AJ低尾稳定化计划）.md`
- `原因分析49（v3AH低尾复跑反弹与v3AI方差十实验计划）.md`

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

`v3AJ / v3aj_scannetpp_lowtail_stability_20260521b` 已完成。本轮只验证 ScanNet++ 的低尾 split `regis1/regis4/regis5`，GPU6 跑 `v3J base-singleton-guard` 复跑，GPU7 跑 `v3X static-partial adaptive retain`。

核心结论：
```text
v3X adaptive retain 不能作为低尾稳定器。
同轮对比中，v3X 在 regis1/regis4/regis5 全部弱于 v3J，低尾三 split 平均 HM 低 0.0217。
v3J 在 regis4/regis5 自然反弹明显，说明 ScanNet++ 的主要问题更像弱监督候选和训练路径方差，而不是 v3J 机制本身失效。
regis1 仍然偏低，并且 Base/Novel 同时下降，后续应作为单独诊断对象，而不是继续盲目扩大 partial evidence。
```

当前主线判断：
```text
ScanNet200: v3J 已经稳定超过 paper，可保留为主线。
ScanNet++: v3J 期望值可能高于 paper，但低尾概率较高，需要先量化方差分布，再决定是否做机制改造。
v3X: 不进入 full5，不继续扩跑。
```

## 2. v3AJ 实验结果

### 2.1 单 split 结果

| 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc |
|---|---|---:|---:|---:|---:|---:|---:|
| v3J base-singleton-guard | regis1 | 0.3631 | 0.6117 | 0.1973 | 0.2984 | 0.4842 | 0.8232 |
| v3J base-singleton-guard | regis4 | 0.3943 | 0.6062 | 0.2530 | 0.3570 | 0.5038 | 0.8189 |
| v3J base-singleton-guard | regis5 | 0.3907 | 0.6265 | 0.2336 | 0.3403 | 0.5000 | 0.8238 |
| v3X adaptive retain | regis1 | 0.3259 | 0.5259 | 0.1925 | 0.2819 | 0.4519 | 0.7677 |
| v3X adaptive retain | regis4 | 0.3677 | 0.5937 | 0.2170 | 0.3179 | 0.4850 | 0.8193 |
| v3X adaptive retain | regis5 | 0.3767 | 0.5989 | 0.2286 | 0.3309 | 0.4964 | 0.8184 |

### 2.2 低尾三 split 均值

| 方法 | n | mIoU | Base | Novel | HM | HM std |
|---|---:|---:|---:|---:|---:|---:|
| v3AI 低尾三 split | 3 | 0.3647 | 0.5983 | 0.2089 | 0.3096 | 0.0019 |
| v3AJ-v3J 低尾复跑 | 3 | 0.3827 | 0.6148 | 0.2280 | 0.3319 | 0.0246 |
| v3AJ-v3X adaptive retain | 3 | 0.3568 | 0.5728 | 0.2127 | 0.3102 | 0.0207 |

相对 `v3AI` 低尾三 split，`v3AJ-v3J` 平均提升：
```text
mIoU +0.0180
Base +0.0165
Novel +0.0191
HM +0.0223
```

相对同轮 `v3J`，`v3X` 平均下降：
```text
mIoU -0.0259
Base -0.0420
Novel -0.0153
HM -0.0217
```

### 2.3 同轮逐 split 差值

`v3J - v3AI`：

| split | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| regis1 | -0.0140 | -0.0200 | -0.0100 | -0.0138 |
| regis4 | +0.0355 | +0.0238 | +0.0432 | +0.0485 |
| regis5 | +0.0326 | +0.0457 | +0.0240 | +0.0323 |

`v3X - v3J`：

| split | mIoU | Base | Novel | HM |
|---|---:|---:|---:|---:|
| regis1 | -0.0372 | -0.0858 | -0.0048 | -0.0165 |
| regis4 | -0.0266 | -0.0125 | -0.0360 | -0.0391 |
| regis5 | -0.0140 | -0.0276 | -0.0050 | -0.0094 |

## 3. 类别级证据

### 3.1 v3J 的自然反弹主要来自局部类和结构类

`regis4` 从 `v3AI` 到 `v3AJ-v3J`，HM 增加 `+0.0485`。主要正向类别：
```text
ceiling lamp: 0.4915 -> 0.7717, +0.2802
sink:         0.2211 -> 0.3603, +0.1392
office chair: 0.4654 -> 0.6024, +0.1370
book:         0.0727 -> 0.1877, +0.1150
window:       0.3115 -> 0.4253, +0.1138
shelf:        0.2998 -> 0.3965, +0.0967
keyboard:     0.1971 -> 0.2704, +0.0733
table:        0.6020 -> 0.6723, +0.0703
```

`regis5` 从 `v3AI` 到 `v3AJ-v3J`，HM 增加 `+0.0323`。主要正向类别：
```text
windowsill: 0.0013 -> 0.2192, +0.2179
table:      0.4666 -> 0.6844, +0.2178
window:     0.2806 -> 0.4865, +0.2059
sink:       0.3718 -> 0.4771, +0.1053
keyboard:   0.0600 -> 0.1568, +0.0968
blinds:     0.1808 -> 0.2717, +0.0909
bottle:     0.0177 -> 0.0884, +0.0707
chair:      0.7112 -> 0.7706, +0.0594
```

这说明低尾并不是所有类别均匀下沉，而是少数局部物体、边界类、薄结构类波动很大。ScanNet++ 的这些类别更依赖弱监督候选质量和训练路径，如果某一轮 pseudo/partial evidence 覆盖较好，HM 会自然反弹。

### 3.2 regis1 是另一种失败形态

`regis1` 从 `v3AI` 到 `v3AJ-v3J` 继续下降，HM `0.3122 -> 0.2984`。主要下降类别：
```text
doorframe:  0.2043 -> 0.0467, -0.1576
window:     0.4675 -> 0.3404, -0.1271
whiteboard: 0.5232 -> 0.4420, -0.0812
trash can:  0.4411 -> 0.3617, -0.0794
bag:        0.2119 -> 0.1332, -0.0787
ceiling lamp: 0.7580 -> 0.7155, -0.0425
```

`regis1` 的特点是 Base 和 Novel 同时掉，不是单纯 Novel 补不起来。这更像 split-specific 的候选覆盖、场景组合或局部类映射问题。后续如果继续低于 `0.305`，应单独做候选审计，而不是继续加 retain 或增大 partial 注入。

### 3.3 v3X 的失败不是随机噪声，而是系统性噪声注入

`v3X` 的原假设是：轻量保留 static partial evidence 可以补 ScanNet++ novel 侧弱监督。但结果相反。典型伤害如下。

`regis1` 中 `v3X - v3J`：
```text
ceiling lamp: 0.7155 -> 0.3983, -0.3172
cabinet:      0.3911 -> 0.1309, -0.2602
table:        0.6064 -> 0.4491, -0.1573
sink:         0.4610 -> 0.3571, -0.1039
keyboard:     0.1959 -> 0.1050, -0.0909
window:       0.3404 -> 0.2648, -0.0756
```

`regis4` 中 `v3X - v3J`：
```text
office chair: 0.6024 -> 0.4016, -0.2008
book:         0.1877 -> 0.0215, -0.1662
windowsill:   0.1766 -> 0.0258, -0.1508
heater:       0.7259 -> 0.6328, -0.0931
telephone:    0.1192 -> 0.0382, -0.0810
monitor:      0.7740 -> 0.6959, -0.0781
```

`regis5` 中 `v3X - v3J`：
```text
windowsill:   0.2192 -> 0.0001, -0.2191
window:       0.4865 -> 0.3205, -0.1660
table:        0.6844 -> 0.5466, -0.1378
box:          0.4043 -> 0.3136, -0.0907
office chair: 0.5937 -> 0.5131, -0.0806
keyboard:     0.1568 -> 0.1021, -0.0547
```

`v3X` 并不是单点伤害，而是在结构类、局部物体类、薄边界类上同时引入扰动。它有时能补个别类，例如 `regis4 sink +0.1507`，但补强被更多类别的下降抵消。因此问题不是“保留力度还不够”，而是“保留下来的 partial evidence 质量没有被充分筛选”。

## 4. 深层原因判断

### 4.1 ScanNet++ 的主问题是候选质量方差，不是候选数量不足

如果只是候选数量不足，`v3X` 增加/保留 partial evidence 后应至少稳定提升 Novel。但实际：
```text
regis1: Novel -0.0048, Base -0.0858
regis4: Novel -0.0360, Base -0.0125
regis5: Novel -0.0050, Base -0.0276
```

这说明更多 partial evidence 既没有稳定补 Novel，还会伤 Base。候选数量不是主矛盾，候选质量、类别选择和训练路径才是主矛盾。

### 4.2 v3J 是保护机制，不是分布稳定器

`v3J base-singleton-guard` 的价值是防止 base-conflict singleton 误伤，因此它在 ScanNet200 上表现稳定。但在 ScanNet++ 上，很多波动来自候选本身的质量和覆盖。v3J 可以避免一类明显错误，却不能保证每次弱监督候选都覆盖到同样好的类别组合。

这解释了两个现象：
```text
ScanNet200 full5: v3AI mean HM = 0.4428，高于 paper 0.4312，且 std 只有 0.0051。
ScanNet++ full5: v3AI mean HM = 0.3173，接近 paper 0.3182，但低尾 split 明显。
```

同一机制在 ScanNet200 稳定、在 ScanNet++ 高方差，说明当前不是普遍代码 bug，而是 ScanNet++ 数据和弱监督候选链路更脆。

### 4.3 regis4/regis5 支持“低尾概率”解释

`v3AI` 的 `regis4/regis5` 是低尾：
```text
regis4 HM = 0.3085
regis5 HM = 0.3080
```

同配置复跑后：
```text
regis4 HM = 0.3570
regis5 HM = 0.3403
```

两者都能自然反弹，而且反弹幅度远大于常规训练小抖动。这说明至少一部分低尾不是 split 固有失败，而是训练路径、候选采样、数据顺序或 partial evidence 组合造成的长尾方差。

### 4.4 regis1 支持“局部 split 诊断”解释

`regis1` 在两轮中都不理想，并且 `v3AJ-v3J` 更低：
```text
v3AI regis1 HM = 0.3122
v3AJ-v3J regis1 HM = 0.2984
```

这提示 `regis1` 可能存在更稳定的困难因素，例如特定 novel 类候选覆盖偏差、训练场景组合不利、边界/薄结构类伪标签质量低，或 base/novel 竞争关系更强。这个问题需要诊断，不适合用“保留更多 partial evidence”粗暴处理。

## 5. 下一步行动规划

### 5.1 立即停止的方向

```text
不把 v3X 扩展到 full5。
不继续做大规模机制扫雷。
不在 GPU0-5 上挂新实验。
不通过增大 partial retain 或扩大候选数直接押注。
```

### 5.2 v3AK：低尾方差量化实验

新实验名：
```text
v3AK / scannetpp_v3j_dual_repeat_gpu67
```

设计目标：
```text
用两个独立 v3J repeat 队列同时复跑 ScanNet++ regis1/regis4/regis5。
GPU6 和 GPU7 各跑一轮，tag 分开，避免实验目录冲突。
核心问题是估计 v3J 在低尾 split 上的分布，而不是测试新机制。
```

实验计划：

| 编号 | GPU | 数据集 | split | 方法 | tag | 目的 |
|---|---:|---|---|---|---|---|
| v3AK-01 | 6 | ScanNet++ | regis1 | v3J | r2 | 判断 regis1 是否持续低尾 |
| v3AK-02 | 6 | ScanNet++ | regis4 | v3J | r2 | 复核 regis4 反弹是否可重复 |
| v3AK-03 | 6 | ScanNet++ | regis5 | v3J | r2 | 复核 regis5 反弹是否可重复 |
| v3AK-04 | 7 | ScanNet++ | regis1 | v3J | r3 | 给 regis1 增加独立样本 |
| v3AK-05 | 7 | ScanNet++ | regis4 | v3J | r3 | 给 regis4 增加独立样本 |
| v3AK-06 | 7 | ScanNet++ | regis5 | v3J | r3 | 给 regis5 增加独立样本 |

执行脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3ak_scannetpp_v3j_dual_repeat_gpu67_20260521.sh
```

日志目录：
```text
/duqifei/duqifei/fewshot/logs/v3ak_v3j_dual_repeat/
```

### 5.3 v3AK 完成后的判定标准

若 `regis4/regis5` 在 r2/r3 中继续保持 HM `>= 0.330`：
```text
说明 regis4/regis5 的低尾主要是方差问题。
后续报告 ScanNet++ 时需要给出 mean/std，并把 v3J 作为主线。
```

若 `regis1` 在 r2/r3 中仍持续低于 HM `0.305`：
```text
regis1 进入单独诊断，不再用全局机制处理。
下一步做候选审计，重点看 doorframe/window/whiteboard/trash can/bag/ceiling lamp 的 partial evidence、base conflict 和类别覆盖。
```

若三个 split 都出现大幅上下跳：
```text
优先做 deterministic candidate/cache 方向，而不是继续改 loss。
需要固定或缓存弱监督候选，减少数据顺序和 candidate sampling 的随机路径。
```

若 r2/r3 均值 HM 明显高于 paper：
```text
ScanNet++ 可以采用 v3J 主线加多轮统计汇报。
后续实验资源优先投入 regis1 诊断和最终 full5 复核。
```

## 6. 下一阶段路线

`v3AK` 完成后按结果进入三条路线之一：

| 路线 | 触发条件 | 下一步 |
|---|---|---|
| A: 方差可接受 | 低尾三 split 均值稳定高于 paper，regis4/regis5 反弹可重复 | 汇总多轮 mean/std，准备最终 full5 口径 |
| B: regis1 单点顽固 | regis1 多轮 HM 仍低于 0.305，regis4/regis5 正常 | 做 regis1 候选审计与类别级日志增强 |
| C: 全局高方差 | r2/r3 中多个 split 大幅跳动 | 做 deterministic candidate/cache，先稳定候选再谈新机制 |

当前最优行动不是马上发明新方法，而是把 `v3J` 在 ScanNet++ 低尾上的真实分布测出来。这样后续每一次机制改动都有清楚参照，不会被单次高点或低点带偏。
