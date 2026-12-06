# 原因分析40：v3T 分桶统计复盘与 v3U 静态 partial 软保留计划

生成时间：2026-05-19

本文严格对齐：

- `行动路线4（可复现性约束下的候选质量主线与v3Q计划）.md`
- `原因分析39（v3S一致性门控失败复盘与v3T分桶统计计划）.md`

统一口径继续固定：

```text
官方 baseline 只使用论文原文 GFS-VL (ours)
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
batch size = 12
rcpl_similarity_chunk_size = 32768
OOM 也不降 bs，不改 chunk
先 regis1，双数据集同方法验证
评价优先 HM，其次 Novel；允许 Base 适度 trade-off，但 HM 不能低于官方 baseline
```

## 1. 本轮实验：v3T singleton-bucket logging-only

v3T 继承 v3J 的训练行为，只增加 `rcpl_v3t_*` 统计：

```text
不改 target
不改 loss
不改 candidate 生成
不改 bs/chunk
```

所以 v3T 的 final 分数只能看作一次 v3J 行为下的随机复跑结果，不能把它当成新方法收益。v3T 真正要回答的是：v3S 把 static 不支持的 dynamic singleton 直接 hard block 后，为什么 ScanNet200 涨、ScanNet++ 崩；这些被 static 判为 empty/partial 的 singleton 里，是否还存在可恢复 Novel evidence。

## 2. 最终指标

| 数据集 | 方法 | mIoU | Base | Novel | HM | ΔHM vs paper |
|---|---|---:|---:|---:|---:|---:|
| ScanNet200 | paper GFS-VL | 0.3923 | 0.6757 | 0.3167 | 0.4312 | - |
| ScanNet200 | v3T logging-only | 0.3888 | 0.6705 | 0.3137 | 0.4274 | -0.38pp |
| ScanNet++ | paper GFS-VL | 0.3702 | 0.6005 | 0.2166 | 0.3182 | - |
| ScanNet++ | v3T logging-only | 0.3808 | 0.6253 | 0.2178 | 0.3231 | +0.49pp |

这个表不能被解读为“v3T 对 ScanNet200 失败、对 ScanNet++ 成功”。因为 v3T 不改变训练行为。更合理的结论是：

```text
1. 当前在线候选链路仍有明显 regis1 方差；
2. 单次 final 分数不足以驱动方法选择；
3. 下一步必须依据分桶统计，而不是依据 v3T final 高低。
```

## 3. 关键分桶统计

| 数据集 | on_base_ignore | add_singleton | add_partial | base_reject | v3T dynamic singleton | static contains | static empty | static partial | static partial contains |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | 1.1550 | 0.0082 | 0.0166 | 0.2327 | 0.0090 | 0.7514 | 0.0660 | 0.2835 | 0.8282 |
| ScanNet++ | 2.0502 | 0.0188 | 0.0632 | 0.4372 | 0.0223 | 0.6222 | 0.2768 | 0.3046 | 0.8908 |

teacher / second-gap 证据：

| 数据集 | dynamic teacher top2 | static-empty teacher top2 | static-empty gap<=0.05 | static-partial teacher top2 | static-partial gap<=0.05 |
|---|---:|---:|---:|---:|---:|
| ScanNet200 | 0.6113 | 0.2568 | 0.1042 | 0.6329 | 0.1898 |
| ScanNet++ | 0.5241 | 0.4710 | 0.2907 | 0.7348 | 0.1473 |

## 4. 深层原因分析

v3S 的核心错误不是“用了 static prototype”，而是把 static 不支持直接解释成应当 ignore。v3T 说明 static 不支持其实有两个性质完全不同的桶：

```text
static-empty:
static prototype 完全不给候选；
可能是真 dynamic-only Novel，也可能是 dynamic 噪声。

static-partial:
static prototype 给出多个候选；
其中相当一部分仍包含 dynamic singleton 的类别。
```

ScanNet++ 的 v3S 会崩，主要因为 static-empty 比例很高：

```text
ScanNet200 static-empty = 0.0660
ScanNet++  static-empty = 0.2768
```

如果把 static-empty 直接 hard block，ScanNet++ 会损失一批 online dynamic prototype 捕捉到的局部 Novel evidence。这个解释和原因分析39一致。

但 v3T 又补充了更细的一层：static-empty 不是通用可恢复桶。

```text
ScanNet200 static-empty teacher top2 = 0.2568
ScanNet++  static-empty teacher top2 = 0.4710
```

这说明 static-empty 在两个数据集上的性质不一致。若下一步把 static-empty 也恢复成监督，很容易变成对 ScanNet++ 的单侧补救，而不是通用方法。

真正跨数据集一致的是 static-partial：

```text
ScanNet200 static-partial contains dynamic = 0.8282
ScanNet++  static-partial contains dynamic = 0.8908
ScanNet200 static-partial teacher top2 = 0.6329
ScanNet++  static-partial teacher top2 = 0.7348
```

这个桶的含义更稳：dynamic singleton 不应该直接 hard 化，但 static prototype 和 teacher 都说明它不是纯噪声。把它直接 ignore 会丢 Novel 信号；把它 hard 化又太尖锐。最合理的动作是把它降成低权重 partial evidence。

## 5. 阶段性结论

当前不能继续做三类事：

```text
1. 不做 v3S repeat / full5；
2. 不把 static-empty 直接恢复成训练监督；
3. 不回到 M04/M05 这种 prob/margin 扫参。
```

当前可以进入一个窄训练 probe：

```text
v3U static-partial soft-retain
```

它的依据不是单次高点，而是 v3T 的双数据集共同统计：static-partial 桶同时具有 static contains 和 teacher top2 支持。

## 6. 下一步：v3U static-partial soft-retain

v3U 继承 v3J，只对 v3J 原本会 ignore 的一小类点做软保留：

```text
dynamic candidate 是 singleton；
该点是 strong base-conflict；
static candidate 是 partial，且 candidate 数量在 2..rcpl_k_max；
static partial 包含 dynamic singleton 类；
teacher novel top2 也包含 dynamic singleton 类；
满足以上条件时，不让它变 hard label，而是转成 low-weight partial。
```

默认实现：

```text
rcpl_v3u_static_partial_soft_retain_enable = True
rcpl_v3u_require_teacher_top2_agree = True
rcpl_v3u_soft_retain_partial_weight = 0.35
```

这不是新的阈值网格。`0.35` 只表示“低强度 partial evidence”，目的是避免 hard singleton 的尖锐梯度，同时避免 v3J 直接 ignore 掉 recoverable Novel。

v3U 明确不做：

```text
不保留 static-empty；
不放宽 v3J 的 base-conflict prob/margin；
不做数据集专属策略；
不改 bs/chunk；
不直接 full5。
```

## 7. 通过和停止规则

v3U first probe 通过条件：

```text
1. ScanNet200 HM 高于 paper 0.4312；
2. ScanNet++ HM 高于 paper 0.3182；
3. 两个数据集 Novel 不低于 paper；
4. v3U_soft_retain_ratio 不是 0，且没有把 partial 数量异常放大。
```

如果通过：

```text
做一次 exact repeat；
repeat 仍双数据集过 paper 后，再讨论 full5。
```

如果失败：

```text
停止 static/prototype agreement 训练方向；
回到 v3J 作为稳定主线；
后续只保留 candidate persistence / prototype EMA / candidate cache 这类可复现性诊断。
```

## 8. 本轮执行记录

新增：

```text
gfs-vl-rcpl-incremental-exp/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain.py
gfs-vl-rcpl-incremental-exp/configs/scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain.py
scripts/run_cqg_v3u_static_partial_soft_retain_chain.py
```

已更新：

```text
gfs-vl-rcpl-incremental-exp/pointcept/engines/train.py
```

已挂起：

```text
v3U static-partial soft-retain
ScanNet200: GPU6
ScanNet++:  GPU7
regis1
batch_size=12
rcpl_similarity_chunk_size=32768
```

链路状态：

```text
exp_chains/cqg_v3u_static_partial_soft_retain_20260519_v3u_static_partial_soft_retain/chain_state.json
logs/cqg_v3u_static_partial_soft_retain_detached.log
```

启动后已确认：

```text
两个 train.log 均已生成；
两个任务均进入 Train loop；
日志中已出现 rcpl_v3u_static_partial_soft_retain_ratio_on_baseline_ignore 等 v3U 统计项。
```
