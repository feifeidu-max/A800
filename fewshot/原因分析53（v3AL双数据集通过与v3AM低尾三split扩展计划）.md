# 原因分析53（v3AL双数据集通过与v3AM低尾三split扩展计划）

生成时间：2026-05-21

本文承接：
- `原因分析52（v3AK方差量化结果与v3AL双数据集v3U复验计划）.md`
- `原因分析51（v3AJ低尾稳定化失败与v3AK方差量化计划）.md`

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

`v3AL / v3u_regis1_dual_dataset_clean_repeat_gpu67` 已成功完成，两个 supervisor 均为 `success`，两个 `train.log` 都有正式 `Val result`。

核心结论：
```text
v3U static-partial soft-retain 在双数据集 regis1 上通过了基本可复现验证。
ScanNet200 regis1: HM=0.4342，高于 paper 0.4312。
ScanNet++ regis1: HM=0.3289，高于 paper 0.3182，也明显高于 v3AK recent mean 0.3051。
v3U 不是 ScanNet++ 专属优化，因为同一个配置在 ScanNet200 上也仍然过 paper。
下一步应扩展到低尾三 split：regis1/regis4/regis5。
```

## 2. v3AL 结果

| 数据集 | 方法 | split | mIoU | Base | Novel | HM | mAcc | allAcc | ΔHM vs paper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | v3U | regis1 | 0.3943 | 0.6593 | 0.3237 | 0.4342 | 0.5480 | 0.8043 | +0.0030 |
| ScanNet++ | v3U | regis1 | 0.3846 | 0.6272 | 0.2229 | 0.3289 | 0.5051 | 0.8045 | +0.0107 |

相对最近低尾参照：
```text
ScanNet++ v3AK regis1 recent mean HM = 0.3051
v3AL ScanNet++ regis1 HM = 0.3289
提升 = +0.0238
```

相对 `v3U first`：
```text
ScanNet200 v3U first HM = 0.4399，v3AL HM = 0.4342，仍过 paper。
ScanNet++ v3U first HM = 0.3250，v3AL HM = 0.3289，复验略高。
```

这说明 `v3U first` 不是一次完全不可复现的高点，至少在 `regis1` 上已经有第二次成功证据。

## 3. 与 v3J / v3AK 对比

### 3.1 ScanNet200

| 方法 | split | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| v3J v3AI | regis1 | 0.3969 | 0.6803 | 0.3214 | 0.4365 |
| v3U first | regis1 | 0.4001 | 0.6867 | 0.3236 | 0.4399 |
| v3U v3AL | regis1 | 0.3943 | 0.6593 | 0.3237 | 0.4342 |

ScanNet200 上，v3AL 的 Base 比 v3J 低，但 Novel 略高，HM 仍然过 paper。它不是比 v3J 全面更强，而是一个 Novel/HM trade-off 较温和的候选机制。

### 3.2 ScanNet++

| 方法 | split | mIoU | Base | Novel | HM |
|---|---|---:|---:|---:|---:|
| v3AK-v3J r2 | regis1 | 0.3549 | 0.5757 | 0.2077 | 0.3052 |
| v3AK-v3J r3 | regis1 | 0.3652 | 0.6078 | 0.2035 | 0.3050 |
| v3U first | regis1 | 0.3588 | 0.5515 | 0.2303 | 0.3250 |
| v3U v3AL | regis1 | 0.3846 | 0.6272 | 0.2229 | 0.3289 |

ScanNet++ 上最关键的是：v3AL 同时恢复了 Base 和 Novel，不再是 `v3U first` 那种强烈牺牲 Base 换 Novel 的形态。因此 v3AL 比 v3U first 更稳健。

## 4. 类别级原因分析

### 4.1 ScanNet++：v3U 修复的是 regis1 最近低尾的关键类别

以 `v3AK r2/r3` 的均值作为最近低尾参照，`v3AL - v3AK_mean` 的主要提升类别：
```text
box:          0.3633 -> 0.4901, +0.1268
blinds:       0.1815 -> 0.3080, +0.1265
heater:       0.6280 -> 0.7171, +0.0891
shelf:        0.3178 -> 0.4041, +0.0863
bag:          0.1275 -> 0.2106, +0.0832
cabinet:      0.3416 -> 0.4239, +0.0823
sink:         0.3361 -> 0.4142, +0.0781
keyboard:     0.2167 -> 0.2867, +0.0700
ceiling lamp: 0.6288 -> 0.6953, +0.0665
window frame: 0.0684 -> 0.1320, +0.0636
door:         0.6287 -> 0.6913, +0.0626
```

这些类别正好是 `原因分析52` 中识别出的 regis1 低尾敏感类：局部物体、薄结构、边界类、上下文依赖强的物体。v3U 的 static-partial soft evidence 对这些类别有明显修复效果。

仍然下降的类别：
```text
doorframe:    0.1342 -> 0.0653, -0.0689
ceiling:      0.8464 -> 0.7910, -0.0554
office chair: 0.5232 -> 0.4722, -0.0509
windowsill:   0.0387 -> 0.0000, -0.0387
bottle:       0.0287 -> 0.0000, -0.0287
```

所以 v3U 不是完美修复，而是把多数关键低尾类拉回，少数类仍存在代价。下一步要看这种代价在其他 split 上是否可接受。

### 4.2 ScanNet200：v3U 保持过线，但存在 Base trade-off

相对 `v3J v3AI regis1`，v3AL 提升的 ScanNet200 类别：
```text
armchair:               +0.0886
paper towel dispenser:  +0.0830
office chair:           +0.0821
ceiling:                +0.0577
monitor:                +0.0576
file cabinet:           +0.0499
microwave:              +0.0432
trash can:              +0.0427
bathroom vanity:        +0.0418
```

下降类别：
```text
bookshelf:       -0.1255
cabinet:         -0.0791
kitchen counter: -0.0627
chair:           -0.0564
backpack:        -0.0523
book:            -0.0477
keyboard:        -0.0411
```

这说明 v3U 在 ScanNet200 上也有 trade-off：它不是稳定单调提升机制，而是重分配部分边界/局部类别的监督方向。好消息是最终 Novel 和 HM 仍过 paper，说明 trade-off 暂时可接受。

## 5. 机制解释

v3U 的核心不是“扩大 partial evidence”，而是只恢复一个窄桶：
```text
dynamic singleton + static partial + static contains dynamic + teacher top2 agree
```

这与失败的 v3X 不同。v3X adaptive retain 在 v3AJ 中三条 ScanNet++ 低尾 split 全部弱于 v3J，说明“更多/自适应保留 partial”会引入噪声。v3U 的有效性来自更窄的证据门槛。

训练统计也支持这一点：
```text
ScanNet200 v3AL:
rcpl_candidate_size = 0.3164
partial_to_hard_ratio = 0.0069
v3U retain/base-conflict-singleton = 0.1417
v3U retain candidate size mean = 0.8584

ScanNet++ v3AL:
rcpl_candidate_size = 0.9284
partial_to_hard_ratio = 0.0469
v3U retain/base-conflict-singleton = 0.2610
v3U retain candidate size mean = 2.5961
teacher top2 agree = 0.9661
```

ScanNet++ 的 partial 影响更大，v3U 也确实在 ScanNet++ 上更明显地触发。关键是它没有像 v3X 那样把 Base 打塌，反而在 v3AL 中 Base 达到 0.6272。

## 6. 当前判断

可以确认：
```text
v3U regis1 双数据集复验通过。
v3U 是当前最值得扩展的 Novel/HM 修复路线。
v3J 仍然是稳定主线，v3U 目前是候选升级线。
```

还不能确认：
```text
v3U 是否能在 full5 上稳定超过 v3J。
v3U 对 regis4/regis5 是否仍然正向。
v3U 在 ScanNet200 其他 split 上是否有更大 Base trade-off。
```

因此下一步不直接 full5，而是先做低尾三 split 扩展：`regis1/regis4/regis5`。这是比 full5 更省资源、但能覆盖当前风险点的折中。

## 7. 下一步行动：v3AM 双数据集低尾三 split

新实验名：
```text
v3AM / v3u_lowtail3_dual_dataset_gpu67
```

实验数量：6 个。

| 编号 | GPU | 数据集 | split | 方法 | 目的 |
|---|---:|---|---|---|---|
| v3AM-01 | 6 | ScanNet200 | regis1 | v3U | regis1 复验，估计 ScanNet200 低尾稳定性 |
| v3AM-02 | 6 | ScanNet200 | regis4 | v3U | 检查 v3U 在 ScanNet200 低尾/代表 split 上是否仍过 paper |
| v3AM-03 | 6 | ScanNet200 | regis5 | v3U | 检查 v3U 是否存在 split-specific Base trade-off |
| v3AM-04 | 7 | ScanNet++ | regis1 | v3U | 再次确认 regis1 修复是否可重复 |
| v3AM-05 | 7 | ScanNet++ | regis4 | v3U | 检查 v3U 是否会破坏已自然反弹的 regis4 |
| v3AM-06 | 7 | ScanNet++ | regis5 | v3U | 检查 v3U 是否会破坏已自然反弹的 regis5 |

执行脚本：
```text
/duqifei/duqifei/fewshot/scripts/run_v3am_v3u_lowtail3_dual_dataset_gpu67_20260521.sh
```

日志目录：
```text
/duqifei/duqifei/fewshot/logs/v3am_v3u_lowtail3/
```

## 8. v3AM 判定标准

最低通过：
```text
ScanNet200 三个 split 平均 HM >= 0.4312，且不允许多个 split 低于 paper。
ScanNet++ 三个 split 平均 HM >= 0.3182。
ScanNet++ regis1 HM >= 0.3182，且最好相对 v3AK recent mean 0.3051 仍有 +0.010。
```

强通过：
```text
ScanNet200 三 split 平均 HM >= 0.438。
ScanNet++ 三 split 平均 HM >= 0.330。
ScanNet++ regis4/regis5 不低于 v3AK-v3J 均值太多。
```

停止/降级：
```text
如果 ScanNet200 多个 split 低于 paper，v3U 不升级。
如果 ScanNet++ regis4/regis5 被 v3U 明显打低，v3U 只保留为 regis1 诊断线，不做 full5。
如果 regis1 再次掉回 0.305 附近，说明 v3AL 仍可能是有利轨迹，需要进一步 repeat 或候选审计。
```

## 9. v3AM 后的路线

若 v3AM 双数据集三 split 通过：
```text
进入 v3U full5 双数据集验证，并与 v3J full5 mean/std 对照。
```

若只有 ScanNet++ 通过，ScanNet200 不通过：
```text
不升级主线；分析 v3U 的 Base trade-off，考虑更保守的 v3U weight 或候选桶限制。
```

若 ScanNet++ regis1 通过但 regis4/regis5 失败：
```text
v3U 只作为 regis1 修复机制，不做全局方法；下一步做 bucket-aware partial weighting 或 candidate persistence logging。
```

当前最重要原则：
```text
用同一配置、同一口径、双数据集验证，不做 ScanNet++ 专属调参。
```
