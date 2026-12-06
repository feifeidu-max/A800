# 原因分析57：v3AO低权重软保留结果与1-shot诊断计划

生成时间：2026-05-22

本文承接：

- `原因分析56（v3AN双方法full5结果复盘与v3AO软保留权重机制实验）.md`
- `行动路线6（1-shot诊断与10-shot候选质量验证计划）.md`

本轮完成实验：

```text
v3AO / v3U-w020 mechanism diagnostic
GPU6: ScanNet200 regis1/regis2/regis5
GPU7: ScanNet++ regis1/regis3/regis4
方法: v3U static-partial soft-retain, partial weight 从 0.35 降到 0.20
配置:
  scannet200/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain_w020.py
  scannetpp/semseg-pt-v3m1-0-gfsregistrain_k5_rcpl_cqg_v3u_static_partial_soft_retain_w020.py
脚本:
  scripts/run_v3ao_v3u_w020_mechanism_gpu67_20260522.sh
```

统一 paper 口径：

```text
ScanNet200 paper:  mIoU/Base/Novel/HM = 0.3923/0.6757/0.3167/0.4312
ScanNet++ paper:   mIoU/Base/Novel/HM = 0.3702/0.6005/0.2166/0.3182
```

## 1. 总结论

v3AO 的低权重 soft-retain 不是简单“更好”或“更差”，而是给出了一个更清楚的机制判断：

```text
把 soft-retain 的触发条件保持不变，只降低监督权重，确实能修复一部分 v3U-w035 的高敏感 split；
但它并没有把 v3U 扩展稳定升级为新的主方法。
```

更具体地说：

```text
ScanNet200: w020 在 regis1/regis2/regis5 全部高于 v3U-w035，三 split 平均 HM=0.4469，也高于这三个 split 上的 v3J 平均 HM=0.4375。
ScanNet++: w020 明显修复 regis3，并显著放大 regis4 的收益；但 regis1 仍然出现 Novel 下滑，说明触发质量问题没有完全被降权解决。
```

因此当前论文主线仍然应保持：

```text
RCCS 主干 = v3J base-conflict singleton guard
RCCS 扩展 = soft-retain 作为 evidence-aware 弱保留模块
v3AO 结论 = soft-retain 需要按数据集 / split / 证据质量自适应校准，不能用固定权重作为最终主方法。
```

## 2. v3AO 实验结果

### 2.1 ScanNet200

| split | v3J HM | v3U-w035 HM | v3AO-w020 HM | w020-v3U | w020-v3J | mIoU | Base | Novel | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regis1 | 0.4329 | 0.4444 | 0.4475 | +0.0031 | +0.0146 | 0.4063 | 0.6718 | 0.3355 | 0.5557 | 0.8139 |
| regis2 | 0.4466 | 0.4307 | 0.4397 | +0.0090 | -0.0069 | 0.3999 | 0.6871 | 0.3233 | 0.5583 | 0.8178 |
| regis5 | 0.4329 | 0.4413 | 0.4534 | +0.0121 | +0.0205 | 0.4117 | 0.6813 | 0.3398 | 0.5657 | 0.8172 |
| mean | 0.4375 | 0.4388 | 0.4469 | +0.0081 | +0.0094 | 0.4060 | 0.6801 | 0.3329 | 0.5599 | 0.8163 |

关键观察：

```text
1. regis2 是 v3U-w035 在 ScanNet200 上最典型的失败 split，HM 从 v3J 的 0.4466 掉到 0.4307；w020 把它修回 0.4397。
2. regis1/regis5 原本就是 v3U 正收益 split，w020 不但没有丢掉收益，还继续抬高 HM。
3. 三个目标 split 上，w020 平均 HM=0.4469，高于 v3J=0.4375 与 v3U=0.4388。
```

这说明 ScanNet200 上的主要问题确实是“soft-retain 监督强度偏大”，而不是 soft-retain 触发桶完全错误。降权后，有效 novel evidence 仍能进入训练，但对强上下文 / base evidence 的扰动变小。

### 2.2 ScanNet++

| split | v3J HM | v3U-w035 HM | v3AO-w020 HM | w020-v3U | w020-v3J | mIoU | Base | Novel | mAcc | allAcc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regis1 | 0.3374 | 0.3241 | 0.3068 | -0.0173 | -0.0306 | 0.3725 | 0.6265 | 0.2031 | 0.4794 | 0.8034 |
| regis3 | 0.3374 | 0.3135 | 0.3203 | +0.0068 | -0.0171 | 0.3774 | 0.6195 | 0.2160 | 0.4747 | 0.8160 |
| regis4 | 0.2947 | 0.3184 | 0.3656 | +0.0472 | +0.0709 | 0.4016 | 0.6134 | 0.2604 | 0.5232 | 0.8120 |
| mean | 0.3232 | 0.3187 | 0.3309 | +0.0122 | +0.0077 | 0.3838 | 0.6198 | 0.2265 | 0.4924 | 0.8105 |

关键观察：

```text
1. regis3 是 v3U-w035 的明显失败 split，w020 从 HM=0.3135 修到 0.3203，但仍低于 v3J 的 0.3374。
2. regis4 是 v3U-w035 的正收益 split，w020 进一步从 0.3184 大幅升到 0.3656，说明该 split 的 soft-retain 桶含有非常有效的 novel evidence。
3. regis1 继续恶化，HM 从 v3U-w035 的 0.3241 降到 0.3068，且 Novel=0.2031 明显偏低。
```

这说明 ScanNet++ 的问题比 ScanNet200 更复杂。固定降权可以减少一部分错误监督强度，但不能修复触发条件本身的 split-dependent 质量问题。

## 3. 训练统计解释

### 3.1 ScanNet200 的 w020 监督非常轻

v3AO-w020 的 ScanNet200 目标三 split 训练统计均值：

| 指标 | mean |
|---|---:|
| candidate_size | 0.3577 |
| candidate_size_on_baseline_ignore | 1.2241 |
| partial_ratio | 0.0045 |
| singleton_ratio | 0.0020 |
| cqg_base_reject_ratio | 0.2161 |
| cqg_base_singleton_blocked_ratio | 0.0006 |
| partial_loss_scale | 0.0064 |
| effective_beta_pl | 0.1000 |

解释：

```text
ScanNet200 上 partial supervision 的总体强度极低，partial_loss_scale 只有约 0.0064。
因此 w020 的作用不是大规模重塑训练目标，而是在极窄的边界区域提供轻量 novel 修正。
```

soft-retain 相关均值：

| 指标 | mean |
|---|---:|
| soft_retain_ratio_on_baseline_ignore | 0.00023 |
| soft_retain_to_base_conflict_singleton_ratio | 0.2043 |
| soft_retain_teacher_top2_agree_ratio | 0.4500 |
| soft_retain_partial_weight_mean | 0.0900 |

这里有个重要细节：配置名是 w020，但实际 `soft_retain_partial_weight_mean` 只有约 `0.09`。说明最终进入训练的有效软保留权重还受到 partial loss scale、候选大小或内部权重计算影响。也就是说，ScanNet200 的 w020 实际上是一个非常轻的局部补证据项。

### 3.2 ScanNet++ 的 w020 仍然更重、更敏感

v3AO-w020 的 ScanNet++ 目标三 split 训练统计均值：

| 指标 | mean |
|---|---:|
| candidate_size | 0.9437 |
| candidate_size_on_baseline_ignore | 2.1115 |
| partial_ratio | 0.0158 |
| singleton_ratio | 0.0062 |
| cqg_base_reject_ratio | 0.3975 |
| cqg_base_singleton_blocked_ratio | 0.0012 |
| partial_loss_scale | 1.0000 |
| effective_beta_pl | 0.0500 |

解释：

```text
ScanNet++ 的候选监督天然更重：candidate_size 更大，base_reject 更高，partial_loss_scale 直接为 1.0。
所以同样的 soft-retain 机制在 ScanNet++ 上会更直接地改变决策边界。
```

soft-retain 相关均值：

| 指标 | mean |
|---|---:|
| soft_retain_ratio_on_baseline_ignore | 0.00057 |
| soft_retain_to_base_conflict_singleton_ratio | 0.2019 |
| soft_retain_teacher_top2_agree_ratio | 0.6554 |
| soft_retain_partial_weight_mean | 0.1311 |

ScanNet++ 的 soft-retain 触发虽然仍是小比例，但其杠杆更大。regis4 的巨大提升说明触发桶可以非常有效；regis1 的继续下滑说明同一触发条件也可能集中到错误新类或错误边界上。

## 4. 深层原因

### 4.1 降权能修复“强度错误”，不能修复“触发错误”

v3AO 的结果可以分解为两类问题：

```text
强度错误：候选本身有价值，但训练权重太大，导致边界扰动过强。
触发错误：候选本身质量不稳定，即使降权，也会把错误方向带进训练。
```

ScanNet200 regis2 的修复更像强度错误：

```text
v3J HM=0.4466
v3U-w035 HM=0.4307
v3AO-w020 HM=0.4397
```

w020 明显恢复，但没有完全回到 v3J。这说明 v3U 的触发桶里有有用证据，也有噪声；降低权重后，有用证据仍发挥作用，噪声伤害减少。

ScanNet++ regis1 更像触发错误：

```text
v3J HM=0.3374
v3U-w035 HM=0.3241
v3AO-w020 HM=0.3068
```

降权没有救回来，反而进一步压低 Novel。这说明问题不是单纯权重大，而是该 split 进入 soft-retain 的候选方向本身不可靠。

### 4.2 regis4 的大涨说明 soft-retain 不是错误方向

ScanNet++ regis4：

```text
v3J HM=0.2947
v3U-w035 HM=0.3184
v3AO-w020 HM=0.3656
Novel 从 v3J 0.1988 → v3U 0.2131 → w020 0.2604
```

这是非常强的机制证据。它说明被 v3J block 的 base-conflict singleton 中，确实存在一部分高价值 novel evidence；如果能以合适强度进入 partial 通道，会显著提升 Novel 和 HM。

所以 soft-retain 不应该被丢掉。正确方向是：

```text
保留 soft-retain 作为扩展模块；
但引入更强的触发质量判断，而不是只调全局权重。
```

### 4.3 论文主线为什么仍应以 v3J 为主

v3AO 让结论更明确：

```text
v3J = 稳定风险截断，适合作为论文主方法核心。
v3U/w020 = 有效但高度依赖证据质量，适合作为扩展分析或可选模块。
```

如果论文把 v3AO 直接作为最终主方法，会遇到两个问题：

1. ScanNet++ regis1 失败难以解释为全局稳定收益。
2. soft-retain 的有效权重和触发桶呈现 split-dependent，当前还没有足够完整的 full5 w020 证据支撑它作为主线。

更稳的写法是：

```text
RCCS 的核心贡献是 base-preserving risk gate。
Evidence-aware soft retention 是对被拦截证据的探索性扩展，展示了风险门并非只能丢弃证据，也可以在多源一致时弱保留。
```

## 5. 与后续 1-shot / 10-shot 路线的关系

v3AO 结束后，不建议继续在 5-shot 上围绕 soft-retain 权重做小步调参。原因：

```text
1. v3J 主线已经足够稳定。
2. v3AO 证明 soft-retain 有价值，但不是现阶段最紧急的论文短板。
3. 当前最大审稿风险已经转移到 shot 完整性：原文有 1-shot 和 5-shot，而我们目前主要是 5-shot。
```

因此下一步应执行 `行动路线6`：

```text
先补 1-shot，确认极低支持样本下 RCCS 与原文 baseline 的差距；
如果 1-shot 弱，则将其解释为候选源质量瓶颈；
随后构造 10-shot，与原文 baseline 同口径对比，验证候选质量提高后 RCCS 是否更有效。
```

这条路线的论文意义更大：

```text
1-shot 是边界条件；
5-shot 是当前主实验；
10-shot 是候选质量增强后的机制验证。
```

## 6. 下一步实验计划：v3AP 1-shot 最小诊断

### 6.1 目标

先做最小但可解释的 1-shot 诊断，而不是立刻 full5：

```text
数据集：ScanNet200 + ScanNet++
split：regis1 / regis3 / regis5
方法：原文 baseline + RCCS guard
GPU：6 跑 ScanNet200，7 跑 ScanNet++
```

### 6.2 为什么先选 regis1/regis3/regis5

这三个 split 覆盖了当前 5-shot 下的不同风险形态：

- regis1：常用于最小对照，历史结果多，便于横向判断。
- regis3：ScanNet200/ScanNet++ 中都能暴露候选质量和 split 方差问题。
- regis5：ScanNet200 上 v3J/v3U 差异较明显，ScanNet++ 中也是低尾/波动相关 split。

如果这三个 split 的 1-shot 已经明显 collapse，就应先做候选统计分析，不急着扩到 full5。

如果三 split 中 RCCS guard 接近或超过 baseline，再补 full5 形成正式 1-shot 表。

### 6.3 v3AP 实验矩阵

| GPU | 数据集 | 方法 | split |
|---|---|---|---|
| 6 | ScanNet200 | baseline-k1 | regis1/regis3/regis5 |
| 6 | ScanNet200 | RCCS guard-k1 | regis1/regis3/regis5 |
| 7 | ScanNet++ | baseline-k1 | regis1/regis3/regis5 |
| 7 | ScanNet++ | RCCS guard-k1 | regis1/regis3/regis5 |

总任务数：12。

### 6.4 预期判断标准

如果 1-shot RCCS guard ≥ baseline：

```text
说明 RCCS 的风险截断在极低样本下也有效，可以考虑补 full5 作为主文结果。
```

如果 1-shot RCCS guard 小幅低于 baseline：

```text
说明 1-shot 下候选源质量开始成为瓶颈，但风险门没有严重破坏训练。
应补 full5 并把 1-shot 写成 stress test。
```

如果 1-shot RCCS guard 明显低于 baseline：

```text
说明当前 RCCS 更依赖候选质量，1-shot 原型太不稳定。
下一步不应继续调 RCCS，而应构造 10-shot，同口径验证“候选质量提升后风险控制更有效”。
```

## 7. 当前结论给论文的写法

v3AO 可以作为论文中的扩展分析，而不是最终主表方法：

```text
We further investigate whether blocked but potentially useful candidates can be softly retained.
Lowering the retention weight improves several high-sensitivity splits and reveals that the retained bucket indeed contains useful novel evidence.
However, its split-dependent behavior suggests that evidence-aware retention should be treated as an auxiliary extension, while the base-conflict guard remains the stable core of RCCS.
```

中文表达：

```text
我们进一步分析了被风险门拦截的候选是否可以弱保留。
降低保留权重后，部分高敏感 split 得到修复，说明被拦截桶中确实存在有用的新类证据。
但该模块仍呈现明显 split 依赖，因此它更适合作为 RCCS 的扩展分析，而不是当前最稳的主干。
```

## 8. 行动结论

当前不再继续围绕 5-shot soft-retain 全局权重做小范围搜索。

下一步执行：

```text
v3AP: 1-shot baseline vs RCCS guard minimal diagnostic
GPU6: ScanNet200 regis1/regis3/regis5
GPU7: ScanNet++ regis1/regis3/regis5
```

实验完成后生成：

```text
原因分析58（v3AP 1-shot诊断与候选源质量边界分析）.md
```

并根据结果决定是否：

```text
补 1-shot full5；
或进入 10-shot 构造和公平对比阶段。
```
